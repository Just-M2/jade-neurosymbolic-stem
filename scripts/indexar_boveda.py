"""Indexador semántico v2 (RAG local por secciones y fórmulas), normalizador YAML, Bases y auditor de Obsidian."""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

from jade_config import (
    ASSETS_VAULT_DIR,
    BASE_PANEL_FILE,
    CONCEPTOS_DIR,
    CONOCIMIENTO_DIR,
    CONTENIDO_DIR,
    CONTENIDO_YAML_ORDER,
    ERRATAS_MD,
    ESQUEMAS_VAULT_DIR,
    FORMULAS_DIR,
    GLOSARIO_MD,
    INDICE_MD,
    INDICE_SEMANTICO_JSON,
    KNOWLEDGE_YAML_ORDER,
    LIBROS_VAULT_DIR,
    MATERIAS_DIR,
    PERFIL_MD,
    PERSONAJE_YAML_ORDER,
    PERSONAJES_DIR,
    PLANTILLAS_VAULT_DIR,
    PROCEDIMIENTOS_DIR,
    RAG_SQLITE_DB,
    VAULT_ROOT,
    asegurar_utf8_stdio,
)
from verificar_formulas import (
    auditar_latex_boveda,
    extraer_formulas_markdown,
    normalizar_math_para_busqueda,
    normalizar_texto_busqueda,
)
from yaml_utils import dump_frontmatter, escribir_texto_atomico, parse_frontmatter

INDEX_SCHEMA_VERSION = 3
_INDICE_MEM_CACHE: dict[str, Any] | None = None


def _es_plantilla(path: Path) -> bool:
    return "_Plantillas" in path.parts


def _escribir_si_cambio(ruta: Path, contenido: str) -> bool:
    """Escribe de forma atómica únicamente si el contenido difiere del archivo actual en disco."""
    if ruta.is_file():
        try:
            if ruta.read_text(encoding="utf-8") == contenido:
                return False
        except OSError:
            pass
    escribir_texto_atomico(ruta, contenido)
    return True

_PAT_WIKILINK = re.compile(r"(!?)\[\[([^\]|#]+)")
_PAT_EQ_NUM = re.compile(r"(?<![A-Za-z0-9_)\]])\(([1-9][0-9]?\.[1-9][0-9]?(?:\.[1-9][0-9]?)?)\)(?!\^|\s*\()")
_PAT_EQ_RANGE = re.compile(r"\becs?\.?\s*([1-9][0-9]?\.[0-9]+)\s*[–-]\s*([1-9][0-9]?\.[0-9]+)", re.IGNORECASE)
_PAT_EQ_SINGLE = re.compile(r"\b(?:ecs?\.?|teorema)\s*([1-9][0-9]?\.[0-9]+)", re.IGNORECASE)
_PAT_PAGE = re.compile(r"(?:pp?\.\s*)([0-9]+(?:\s*[–-]\s*[0-9]+)?)", re.IGNORECASE)
_PAT_FILE_URL = re.compile(r"file:///[^\s)]+")
_PAT_HEADING_PAGE = re.compile(
    r"(?:p[aá]gina\s+([0-9]+)|libro\s+pp?\.\s*([0-9]+)(?:\s*[–-]\s*([0-9]+))?|\bpp?\.\s*([0-9]+)(?:\s*[–-]\s*([0-9]+))?)",
    re.IGNORECASE,
)
_PAT_QUERY_PAGE = re.compile(r"\b(?:p[aá]g(?:ina)?\.?|pp?\.)\s*([0-9]+)\b", re.IGNORECASE)
_PAT_QUERY_EQ = re.compile(r"\b([0-9]+\.[0-9]+(?:\.[0-9]+)?)\b")

_STOPWORDS_ES = frozenset(
    {
        "a",
        "al",
        "algo",
        "con",
        "como",
        "de",
        "del",
        "el",
        "ella",
        "en",
        "entre",
        "es",
        "esta",
        "este",
        "la",
        "las",
        "le",
        "lo",
        "los",
        "mas",
        "o",
        "para",
        "por",
        "que",
        "se",
        "si",
        "sin",
        "sobre",
        "su",
        "sus",
        "un",
        "una",
        "uno",
        "y",
    }
)


def _inferir_tipo_nota(path: Path) -> str:
    parts = set(path.relative_to(VAULT_ROOT).parts)
    if "Conceptos" in parts:
        return "concepto"
    if "Formulas" in parts:
        return "formula"
    if "Procedimientos" in parts:
        return "procedimiento"
    if "Personajes" in parts:
        return "personaje"
    if "Materias" in parts:
        return "moc"
    if "Contenido" in parts:
        return "contenido-libro"
    if "Libros" in parts:
        return "ficha-libro"
    if path.stem == "Glosario-y-Simbologia":
        return "glosario"
    if path.stem == "Erratas-de-Libros":
        return "erratas"
    return "indice"


def _limpiar_fuente_libro(fuente_raw: str | None) -> str | None:
    if not fuente_raw:
        return None
    m = re.search(r"\[\[([^\]|]+)\]\]", str(fuente_raw))
    if m:
        return f"[[{m.group(1)}]]"
    if "Zill" in str(fuente_raw):
        return "[[Zill-Wright-Matematicas-1]]"
    if "Castillo" in str(fuente_raw):
        return "[[Castillo-1997-Resistencia-de-Materiales]]"
    return str(fuente_raw)


def _extraer_capitulo_pagina(meta: dict[str, Any], body: str) -> str:
    if meta.get("capitulo_pagina"):
        return str(meta["capitulo_pagina"])
    fuente = str(meta.get("fuente") or "")
    m = re.search(r"\(([^)]*pp?\.\s*[^)]+)\)", fuente)
    if m:
        return m.group(1)
    m2 = _PAT_PAGE.search(body)
    return m2.group(0) if m2 else ""


def _extraer_ecuaciones(body: str) -> list[str]:
    ecs: set[str] = set(_PAT_EQ_NUM.findall(body))
    ecs.update(_PAT_EQ_SINGLE.findall(body))
    for a_str, b_str in _PAT_EQ_RANGE.findall(body):
        ecs.add(a_str)
        ecs.add(b_str)
        a_parts = a_str.split(".")
        b_parts = b_str.split(".")
        if len(a_parts) == 2 and len(b_parts) == 2 and a_parts[0] == b_parts[0]:
            try:
                start, end = int(a_parts[1]), int(b_parts[1])
                if 0 <= end - start <= 25:
                    for n in range(start, end + 1):
                        ecs.add(f"{a_parts[0]}.{n}")
            except ValueError:
                pass
    return sorted(ecs)


def _paginas_en_encabezado(heading_text: str) -> list[int]:
    """Extrae páginas impresas de un encabezado (priorizando `Libro pp.` sobre `PDF pp.`)."""
    txt = heading_text
    # Si trae ambos (ej. "PDF pp. 39-40 / Libro pp. 12-13"), priorizar la parte de Libro
    m_libro = re.search(r"libro\s+pp?\.\s*([0-9]+)(?:\s*[–-]\s*([0-9]+))?", txt, re.IGNORECASE)
    if m_libro:
        a = int(m_libro.group(1))
        b = int(m_libro.group(2)) if m_libro.group(2) else a
        return list(range(a, b + 1)) if 0 <= b - a <= 40 else [a]

    # Evitar capturar "PDF pp. 20-27" como páginas impresas si es el único marcador con "PDF"
    if re.search(r"\bpdf\s+pp?\.", txt, re.IGNORECASE) and not re.search(r"p[aá]gina\s+[0-9]+", txt, re.IGNORECASE):
        return []

    paginas: set[int] = set()
    for m in _PAT_HEADING_PAGE.finditer(txt):
        if m.group(1):
            paginas.add(int(m.group(1)))
        elif m.group(4):
            a = int(m.group(4))
            b = int(m.group(5)) if m.group(5) else a
            if 0 <= b - a <= 40:
                paginas.update(range(a, b + 1))
            else:
                paginas.add(a)
    return sorted(paginas)


def _limpiar_para_snippet(raw: str, max_len: int = 900) -> str:
    txt = re.sub(r"```.*?```", " [codigo] ", raw, flags=re.S)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt[:max_len]


def _extraer_secciones(txt: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Divide un Markdown en encabezados completos y secciones indexables con rango de líneas exacto."""
    lines = txt.splitlines()
    headings: list[dict[str, Any]] = []
    secciones: list[dict[str, Any]] = []

    in_frontmatter = bool(lines and lines[0].strip() == "---")
    fm_end = 0
    if in_frontmatter:
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                fm_end = i + 1
                break

    in_code = False
    heading_positions: list[tuple[int, int, str]] = []
    for idx in range(fm_end, len(lines)):
        ln = lines[idx]
        stripped = ln.lstrip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if ln.startswith("#"):
            hashes = len(ln) - len(ln.lstrip("#"))
            titulo = ln.lstrip("#").strip()
            if titulo:
                linea_1 = idx + 1
                headings.append({"linea": linea_1, "nivel": hashes, "texto": titulo})
                heading_positions.append((idx, hashes, titulo))

    if not heading_positions:
        cuerpo = "\n".join(lines[fm_end:])
        snip = _limpiar_para_snippet(cuerpo)
        if snip:
            secciones.append(
                {
                    "titulo": "Documento",
                    "linea_inicio": fm_end + 1,
                    "linea_fin": len(lines),
                    "pagina": [],
                    "texto": snip,
                    "texto_norm": normalizar_texto_busqueda(snip) + " " + normalizar_math_para_busqueda(snip),
                }
            )
        return headings, secciones

    for pos_i, (start_idx, _nivel, titulo) in enumerate(heading_positions):
        end_idx = heading_positions[pos_i + 1][0] if pos_i + 1 < len(heading_positions) else len(lines)
        bloque = "\n".join(lines[start_idx + 1 : end_idx]).strip()
        snip = _limpiar_para_snippet(bloque, max_len=1100)
        pags = _paginas_en_encabezado(titulo)
        norm_base = normalizar_texto_busqueda(f"{titulo} {snip}")
        math_norm = normalizar_math_para_busqueda(snip) if ("$" in snip or "\\" in snip or any(c in snip for c in "σΔ∂απ∞≤≥∈")) else ""
        secciones.append(
            {
                "titulo": titulo,
                "linea_inicio": start_idx + 1,
                "linea_fin": max(start_idx + 1, end_idx),
                "pagina": pags,
                "texto": snip,
                "texto_norm": f"{norm_base} {math_norm}".strip(),
            }
        )

    return headings, secciones


def _truncar_sin_romper_latex(texto: str, max_len: int = 380) -> str:
    s = texto.strip()
    if len(s) <= max_len:
        return s
    corte = s[:max_len].rstrip()
    if len(re.findall(r"(?<!\\)\$", corte)) % 2 != 0:
        last_dollar = corte.rfind("$")
        if last_dollar > 0:
            corte = corte[:last_dollar].rstrip()
    return corte + "…"


def _extraer_erratas(txt: str) -> list[dict[str, Any]]:
    erratas: list[dict[str, Any]] = []
    lines = txt.splitlines()
    for idx, ln in enumerate(lines, start=1):
        low = ln.lower()
        if "errata" in low or "(sic" in low or "⚠️" in ln:
            texto = ln.strip()
            if texto.startswith("> [!WARNING]") and idx < len(lines) and lines[idx].strip().startswith(">"):
                texto = f"{texto.lstrip('> ').strip()} — {lines[idx].strip().lstrip('> ').strip()}"
            erratas.append({"linea": idx, "texto": _truncar_sin_romper_latex(texto, max_len=460)})
    return erratas


def _extraer_glosario_entradas(txt: str) -> list[dict[str, Any]]:
    entradas: list[dict[str, Any]] = []
    for idx, ln in enumerate(txt.splitlines(), start=1):
        s = ln.strip()
        if not s.startswith("|") or s.startswith("| :---") or s.startswith("| Término") or s.startswith("| Símbolo"):
            continue
        celdas = [c.strip() for c in s.strip("|").split("|")]
        if len(celdas) >= 2 and celdas[0]:
            termino = celdas[0].replace("**", "").strip()
            significado = celdas[1].strip()
            fuente = celdas[2].strip() if len(celdas) >= 3 else ""
            entradas.append(
                {
                    "linea": idx,
                    "termino": termino,
                    "significado": significado,
                    "fuente": fuente,
                    "norm": (
                        normalizar_texto_busqueda(f"{termino} {significado} {fuente}")
                        + " "
                        + normalizar_math_para_busqueda(f"{termino} {significado}")
                    ).strip(),
                }
            )
    return entradas


def _inferir_esquema_visual(tipo: str, body: str) -> str:
    if tipo in ("formula", "procedimiento"):
        return "no-aplica"
    if re.search(r"(!?)\[\[[^\]]+\.(?:html|png|gif|mp4|svg)\b", body, re.IGNORECASE):
        return "completo"
    return "pendiente"


def normalizar_yaml_boveda() -> list[str]:
    """Unifica el esquema YAML en todas las notas de Conocimiento/ sin alterar su contenido."""
    modificados: list[str] = []

    for folder in (CONCEPTOS_DIR, FORMULAS_DIR, PROCEDIMIENTOS_DIR):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*.md")):
            if _es_plantilla(path):
                continue
            original = path.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(original)
            tipo = _inferir_tipo_nota(path)
            updates: dict[str, Any] = {
                "tipo": meta.get("tipo") or tipo,
                "materia": meta.get("materia") or "Sin clasificar",
                "aliases": meta.get("aliases") if isinstance(meta.get("aliases"), list) else [],
                "fuente_libro": meta.get("fuente_libro") or _limpiar_fuente_libro(meta.get("fuente")),
                "capitulo_pagina": _extraer_capitulo_pagina(meta, body),
                "prerrequisitos": meta.get("prerrequisitos") if isinstance(meta.get("prerrequisitos"), list) else [],
                "conecta_con": meta.get("conecta_con") if isinstance(meta.get("conecta_con"), list) else [],
                "estado_fuente": meta.get("estado_fuente") or meta.get("estado") or "verificado",
                "esquema_visual": meta.get("esquema_visual") or _inferir_esquema_visual(tipo, body),
                "dominio_usuario": meta.get("dominio_usuario") if meta.get("dominio_usuario") is not None else 0,
                "proximo_repaso": meta.get("proximo_repaso"),
            }
            if meta.get("fecha"):
                updates["fecha"] = meta["fecha"]

            clean_meta = {k: v for k, v in meta.items() if k not in ("fuente", "estado")}
            clean_meta.update(updates)
            nuevo = dump_frontmatter(clean_meta, preferred_order=KNOWLEDGE_YAML_ORDER) + body
            if nuevo != original:
                escribir_texto_atomico(path, nuevo)
                modificados.append(str(path.relative_to(VAULT_ROOT)))

    if PERSONAJES_DIR.exists():
        for path in sorted(PERSONAJES_DIR.glob("*.md")):
            original = path.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(original)
            updates = {
                "tipo": meta.get("tipo") or "personaje",
                "aliases": meta.get("aliases") if isinstance(meta.get("aliases"), list) else [],
                "epoca": meta.get("epoca") or "",
                "areas": meta.get("areas") if isinstance(meta.get("areas"), list) else [],
                "fuente_libro": meta.get("fuente_libro") or _limpiar_fuente_libro(meta.get("fuente")),
                "conecta_con": meta.get("conecta_con") if isinstance(meta.get("conecta_con"), list) else [],
                "estado_fuente": meta.get("estado_fuente") or meta.get("estado") or "verificado",
            }
            clean_meta = {k: v for k, v in meta.items() if k not in ("fuente", "estado")}
            clean_meta.update(updates)
            nuevo = dump_frontmatter(clean_meta, preferred_order=PERSONAJE_YAML_ORDER) + body
            if nuevo != original:
                escribir_texto_atomico(path, nuevo)
                modificados.append(str(path.relative_to(VAULT_ROOT)))

    if CONTENIDO_DIR.exists():
        for path in sorted(CONTENIDO_DIR.rglob("*.md")):
            original = path.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(original)
            fuente_lib = meta.get("fuente_libro") or meta.get("libro") or _limpiar_fuente_libro(meta.get("fuente"))
            updates = {
                "tipo": "contenido-libro",
                "materia": meta.get("materia") or "Sin clasificar",
                "aliases": meta.get("aliases") if isinstance(meta.get("aliases"), list) else [],
                "fuente_libro": fuente_lib or "",
                "autores": meta.get("autores") or "",
                "anio": meta.get("anio") or "",
                "rango_paginas": meta.get("rango_paginas") or "",
                "estado_fuente": meta.get("estado_fuente") or "verificado",
            }
            clean_meta = {k: v for k, v in meta.items() if k not in ("libro", "fuente", "estado")}
            clean_meta.update(updates)
            nuevo = dump_frontmatter(clean_meta, preferred_order=CONTENIDO_YAML_ORDER) + body
            if nuevo != original:
                escribir_texto_atomico(path, nuevo)
                modificados.append(str(path.relative_to(VAULT_ROOT)))

    return modificados


def _parsear_documento_indice(path: Path, st_mtime_ns: int, st_size: int) -> dict[str, Any]:
    """Parsea un único archivo Markdown de Conocimiento/ para el índice RAG v2."""
    txt = path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(txt)
    tipo = meta.get("tipo") or _inferir_tipo_nota(path)
    headings, secciones = _extraer_secciones(txt)
    ecuaciones = _extraer_ecuaciones(body)
    formulas = extraer_formulas_markdown(txt)
    erratas = [] if tipo in ("erratas", "moc") else _extraer_erratas(txt)
    links = sorted({tgt for _, tgt in _PAT_WIKILINK.findall(body)})

    aliases = [str(a).strip() for a in (meta.get("aliases") or []) if str(a).strip()] if isinstance(meta.get("aliases"), list) else []
    kw_match = re.search(r"\*\*Palabras clave:\*\*\s*(.+)", body)
    palabras_clave = [k.strip(" .") for k in kw_match.group(1).split(",") if k.strip(" .")] if kw_match else []
    if not palabras_clave:
        bold_terms = re.findall(r"^\s*[-*]\s+\*\*([^:*]{3,55}):?\*\*", body, flags=re.M)
        palabras_clave = list(dict.fromkeys(t.strip(" .:") for t in bold_terms))[:12]

    resumen_lineas = [
        ln.strip()
        for ln in body.splitlines()
        if ln.strip() and not ln.startswith("#") and not ln.startswith("- **Fuente")
    ][:3]

    paginas_archivadas: list[int] = []
    if tipo in ("contenido-libro", "archivo-libro-fisico"):
        pags_set: set[int] = set()
        for sec in secciones:
            pags_set.update(sec.get("pagina") or [])
        paginas_archivadas = sorted(pags_set)

    doc_entry: dict[str, Any] = {
        "slug": path.stem,
        "ruta": str(path.relative_to(VAULT_ROOT)).replace("\\", "/"),
        "tipo": tipo,
        "materia": meta.get("materia") or "",
        "aliases": aliases,
        "fuente_libro": meta.get("fuente_libro") or meta.get("libro") or "",
        "capitulo_pagina": meta.get("capitulo_pagina") or "",
        "estado_fuente": meta.get("estado_fuente") or meta.get("estado") or "",
        "esquema_visual": meta.get("esquema_visual") or "",
        "epoca": meta.get("epoca") or "",
        "areas": meta.get("areas") if isinstance(meta.get("areas"), list) else [],
        "dominio_usuario": meta.get("dominio_usuario", 0),
        "proximo_repaso": meta.get("proximo_repaso"),
        "prerrequisitos": meta.get("prerrequisitos") or [],
        "conecta_con": meta.get("conecta_con") or [],
        "palabras_clave": palabras_clave,
        "ecuaciones": ecuaciones,
        "formulas": formulas[:80],
        "paginas_archivadas": paginas_archivadas,
        "erratas": erratas[:40],
        "titulos": headings,
        "secciones": secciones,
        "enlaces": links,
        "extracto": " ".join(resumen_lineas)[:280],
        "file_mtime_ns": st_mtime_ns,
        "file_size": st_size,
    }
    if tipo == "glosario":
        doc_entry["glosario_entradas"] = _extraer_glosario_entradas(txt)
    return doc_entry


def sincronizar_sqlite_fts(payload: dict[str, Any], db_path: Path = RAG_SQLITE_DB) -> dict[str, Any]:
    """Sincroniza incrementalmente el índice en una base SQLite local (WAL + FTS5) para búsqueda O(1)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    docs = payload.get("documentos", [])
    actualizados = 0
    eliminados = 0

    with contextlib.closing(sqlite3.connect(str(db_path), timeout=5.0)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documentos_meta (
                slug TEXT PRIMARY KEY,
                ruta TEXT NOT NULL,
                tipo TEXT,
                materia TEXT,
                file_mtime_ns INTEGER,
                file_size INTEGER,
                json_doc TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS secciones_fts USING fts5(
                slug,
                tipo,
                materia,
                titulo,
                linea_inicio UNINDEXED,
                linea_fin UNINDEXED,
                texto_norm,
                formulas_norm
            );
            """
        )
        prev_rows = {
            row[0]: (row[1], row[2])
            for row in conn.execute("SELECT slug, file_mtime_ns, file_size FROM documentos_meta")
        }
        current_slugs = {d["slug"] for d in docs}

        for old_slug in set(prev_rows) - current_slugs:
            conn.execute("DELETE FROM documentos_meta WHERE slug = ?", (old_slug,))
            conn.execute("DELETE FROM secciones_fts WHERE slug = ?", (old_slug,))
            eliminados += 1

        for doc in docs:
            slug = doc["slug"]
            m_ns = int(doc.get("file_mtime_ns") or 0)
            f_sz = int(doc.get("file_size") or 0)
            if slug in prev_rows and prev_rows[slug] == (m_ns, f_sz) and m_ns > 0:
                continue

            conn.execute("DELETE FROM secciones_fts WHERE slug = ?", (slug,))
            formulas_blob = " ".join(fm.get("norm", "") for fm in doc.get("formulas", []))
            meta_blob = normalizar_texto_busqueda(
                f"{slug.replace('-', ' ')} {' '.join(doc.get('aliases', []))} {doc.get('materia', '')} "
                f"{doc.get('capitulo_pagina', '')} {' '.join(doc.get('palabras_clave', []))} "
                f"{' '.join(doc.get('ecuaciones', []))}"
            )
            secciones = doc.get("secciones") or []
            if secciones:
                rows_fts = [
                    (
                        slug,
                        doc.get("tipo", ""),
                        doc.get("materia", ""),
                        sec.get("titulo", ""),
                        int(sec.get("linea_inicio", 1)),
                        int(sec.get("linea_fin", 1)),
                        f"{meta_blob} {sec.get('texto_norm', '')}".strip(),
                        formulas_blob,
                    )
                    for sec in secciones
                ]
                conn.executemany(
                    "INSERT INTO secciones_fts (slug, tipo, materia, titulo, linea_inicio, linea_fin, texto_norm, formulas_norm) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    rows_fts,
                )
            else:
                conn.execute(
                    "INSERT INTO secciones_fts (slug, tipo, materia, titulo, linea_inicio, linea_fin, texto_norm, formulas_norm) "
                    "VALUES (?, ?, ?, ?, 1, 1, ?, ?)",
                    (slug, doc.get("tipo", ""), doc.get("materia", ""), slug, meta_blob, formulas_blob),
                )

            conn.execute(
                "INSERT OR REPLACE INTO documentos_meta (slug, ruta, tipo, materia, file_mtime_ns, file_size, json_doc) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    slug,
                    doc.get("ruta", ""),
                    doc.get("tipo", ""),
                    doc.get("materia", ""),
                    m_ns,
                    f_sz,
                    json.dumps(doc, ensure_ascii=False),
                ),
            )
            actualizados += 1
        conn.commit()

    return {"db": str(db_path), "actualizados": actualizados, "eliminados": eliminados, "total": len(docs)}


def consultar_fts_sqlite(query: str, limite: int = 12, db_path: Path = RAG_SQLITE_DB) -> list[dict[str, Any]]:
    """Consulta rápida O(1) en la tabla virtual SQLite FTS5 con ranking BM25."""
    if not db_path.is_file():
        construir_indice_semantico()
    q_norm = normalizar_texto_busqueda(query)
    q_math = normalizar_math_para_busqueda(query)
    tokens = [
        t
        for t in dict.fromkeys(re.findall(r"[a-z0-9_]+", f"{q_norm} {q_math}"))
        if t not in _STOPWORDS_ES and len(t) >= 2
    ]
    if not tokens:
        return []
    fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:8])
    resultados: list[dict[str, Any]] = []
    try:
        with contextlib.closing(sqlite3.connect(str(db_path), timeout=3.0)) as conn:
            cur = conn.execute(
                """
                SELECT slug, tipo, materia, titulo, linea_inicio, linea_fin, bm25(secciones_fts) AS rank
                FROM secciones_fts
                WHERE secciones_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_expr, limite),
            )
            for row in cur:
                resultados.append(
                    {
                        "slug": row[0],
                        "tipo": row[1],
                        "materia": row[2],
                        "titulo": row[3],
                        "linea_inicio": int(row[4]),
                        "linea_fin": int(row[5]),
                        "bm25": round(float(row[6]), 4),
                    }
                )
    except Exception:
        return []
    return resultados


def construir_indice_semantico(forzar_completo: bool = False) -> dict[str, Any]:
    """Construye o actualiza incrementalmente O(1) el índice JSON v2 y la base SQLite FTS5."""
    global _INDICE_MEM_CACHE
    prev_by_ruta: dict[str, dict[str, Any]] = {}
    if not forzar_completo:
        if _INDICE_MEM_CACHE and int(_INDICE_MEM_CACHE.get("schema_version", 0)) == INDEX_SCHEMA_VERSION:
            prev_by_ruta = {d["ruta"]: d for d in _INDICE_MEM_CACHE.get("documentos", []) if "ruta" in d}
        elif INDICE_SEMANTICO_JSON.is_file():
            try:
                prev_data = json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))
                if int(prev_data.get("schema_version", 0)) == INDEX_SCHEMA_VERSION:
                    prev_by_ruta = {d["ruta"]: d for d in prev_data.get("documentos", []) if "ruta" in d}
            except Exception:
                prev_by_ruta = {}

    documentos: list[dict[str, Any]] = []
    md_paths = sorted(p for p in CONOCIMIENTO_DIR.rglob("*.md") if not _es_plantilla(p))
    mtime_max = 0.0
    reparseados = 0
    reutilizados = 0

    for path in md_paths:
        st = path.stat()
        mtime_max = max(mtime_max, st.st_mtime)
        rel_ruta = str(path.relative_to(VAULT_ROOT)).replace("\\", "/")
        prev_doc = prev_by_ruta.get(rel_ruta)
        if (
            prev_doc is not None
            and prev_doc.get("file_mtime_ns") == st.st_mtime_ns
            and prev_doc.get("file_size") == st.st_size
        ):
            documentos.append(prev_doc)
            reutilizados += 1
        else:
            documentos.append(_parsear_documento_indice(path, st.st_mtime_ns, st.st_size))
            reparseados += 1

    cambio_estructura = reparseados > 0 or len(documentos) != len(prev_by_ruta) or not INDICE_SEMANTICO_JSON.is_file()
    payload = {
        "schema_version": INDEX_SCHEMA_VERSION,
        "mtime_max": mtime_max,
        "total_documentos": len(documentos),
        "archivos_reparseados": reparseados,
        "archivos_reutilizados": reutilizados,
        "documentos": documentos,
    }
    _INDICE_MEM_CACHE = payload
    if cambio_estructura:
        _escribir_si_cambio(INDICE_SEMANTICO_JSON, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    if cambio_estructura or not RAG_SQLITE_DB.is_file():
        try:
            sincronizar_sqlite_fts(payload)
        except Exception:
            pass
    return payload


def _indice_necesita_reconstruccion() -> bool:
    if not INDICE_SEMANTICO_JSON.exists():
        return True
    try:
        data = _INDICE_MEM_CACHE or json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))
        if int(data.get("schema_version", 1)) < INDEX_SCHEMA_VERSION:
            return True
        md_paths = [p for p in CONOCIMIENTO_DIR.rglob("*.md") if not _es_plantilla(p)]
        if len(md_paths) != int(data.get("total_documentos", -1)):
            return True
        mtime_idx = float(data.get("mtime_max", 0.0))
        latest = max((p.stat().st_mtime for p in md_paths), default=0.0)
        return latest > mtime_idx + 1e-6
    except Exception:
        return True


def generar_obsidian_base() -> Path:
    """Genera JADE-Panel.base con vistas de repasos, mapa, fórmulas, esquemas, biblioteca y personajes."""
    base_yaml = """filters:
  and:
    - file.inFolder("Conocimiento")
    - '!file.inFolder("Conocimiento/_Plantillas")'
    - or:
        - tipo == "concepto"
        - tipo == "formula"
        - tipo == "procedimiento"
        - tipo == "ficha-libro"
        - tipo == "personaje"
properties:
  tipo:
    displayName: Tipo
  materia:
    displayName: Materia
  capitulo_pagina:
    displayName: Cap / Pág
  dominio_usuario:
    displayName: Dominio (0-5)
  proximo_repaso:
    displayName: Próximo repaso
  estado_fuente:
    displayName: Fuente
  esquema_visual:
    displayName: Esquema visual
  formato:
    displayName: Formato
  ultima_pagina_archivada:
    displayName: Última pág.
  offset_pdf:
    displayName: Offset PDF
  epoca:
    displayName: Época
  areas:
    displayName: Áreas
views:
  - type: table
    name: Repasos pendientes
    filters:
      and:
        - tipo != "ficha-libro"
        - tipo != "personaje"
        - dominio_usuario > 0
        - proximo_repaso != null
    order:
      - file.name
      - materia
      - dominio_usuario
      - proximo_repaso
      - capitulo_pagina
  - type: table
    name: Mapa de Conceptos y Fórmulas
    filters:
      and:
        - tipo != "ficha-libro"
        - tipo != "personaje"
    order:
      - file.name
      - tipo
      - materia
      - capitulo_pagina
      - prerrequisitos
      - esquema_visual
      - dominio_usuario
  - type: table
    name: Fórmulas por materia
    filters:
      and:
        - tipo == "formula"
    order:
      - file.name
      - materia
      - capitulo_pagina
      - dominio_usuario
      - proximo_repaso
  - type: table
    name: Sin estudiar aún
    filters:
      and:
        - tipo != "ficha-libro"
        - tipo != "personaje"
        - dominio_usuario == 0
    order:
      - file.name
      - tipo
      - materia
      - capitulo_pagina
      - prerrequisitos
  - type: table
    name: Esquemas visuales pendientes
    filters:
      and:
        - tipo == "concepto"
        - esquema_visual == "pendiente"
    order:
      - file.name
      - materia
      - capitulo_pagina
      - dominio_usuario
  - type: table
    name: Biblioteca y avance
    filters:
      and:
        - tipo == "ficha-libro"
    order:
      - file.name
      - materia
      - formato
      - ultima_pagina_archivada
      - offset_pdf
  - type: table
    name: Personajes históricos
    filters:
      and:
        - tipo == "personaje"
    order:
      - file.name
      - epoca
      - areas
      - fuente_libro
"""
    _escribir_si_cambio(BASE_PANEL_FILE, base_yaml)
    return BASE_PANEL_FILE


def _seccion_para_linea(doc: dict[str, Any], linea: int) -> str:
    for sec in doc.get("secciones", []):
        if sec["linea_inicio"] <= linea <= sec["linea_fin"]:
            return str(sec["titulo"])
    return doc["slug"]


def generar_erratas_md(indice: dict[str, Any] | None = None) -> Path:
    """Genera/actualiza automáticamente Conocimiento/Erratas-de-Libros.md a partir de toda la bóveda."""
    data = indice or (
        json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))
        if INDICE_SEMANTICO_JSON.exists()
        else construir_indice_semantico()
    )
    grupos: list[tuple[str, list[dict[str, Any]]]] = []
    total_erratas = 0
    for doc in data.get("documentos", []):
        if doc.get("tipo") in ("erratas", "moc"):
            continue
        errs = doc.get("erratas") or []
        if not errs:
            continue
        filas = []
        for er in errs:
            txt = str(er.get("texto") or "").strip()
            if not txt:
                continue
            filas.append(
                {
                    "linea": er["linea"],
                    "ubicacion": _seccion_para_linea(doc, int(er["linea"])),
                    "texto": txt,
                }
            )
        if filas:
            grupos.append((doc["slug"], filas))
            total_erratas += len(filas)

    lines = [
        "---",
        "tipo: erratas",
        'aliases: ["Erratas", "Catálogo de Erratas", "Errores de Libros"]',
        "estado_fuente: verificado",
        "---",
        "",
        "# Catálogo Vivo de Erratas de Libros",
        "",
        f"> Generado automáticamente por `indexar_boveda.py` (**{total_erratas}** erratas/advertencias editoriales detectadas en la bóveda).  ",
        "> Úsalo como escudo anti-trampas al estudiar o preparar exámenes.",
        "",
    ]
    if not grupos:
        lines.append("- *(Sin erratas registradas todavía).*")
    else:
        for slug, filas in grupos:
            lines.append(f"## [[{slug}]]")
            for f in filas:
                detalle = f["texto"].lstrip("> ").strip()
                lines.append(f"- **{f['ubicacion']}** *(L{f['linea']})*: {detalle}")
            lines.append("")

    _escribir_si_cambio(ERRATAS_MD, "\n".join(lines).rstrip() + "\n")
    return ERRATAS_MD


def _slug_materia(materia: str) -> str:
    norm = normalizar_texto_busqueda(materia)
    palabras = [p for p in re.findall(r"[a-z0-9]+", norm) if p]
    minus = {"de", "del", "la", "las", "el", "los", "y", "e", "en", "a"}
    partes = [p if (i > 0 and p in minus) else p.capitalize() for i, p in enumerate(palabras)]
    return "-".join(partes) or "General"


def _limpiar_ref(ref: str) -> str:
    m = re.search(r"\[\[([^\]|#]+)", str(ref))
    return m.group(1).strip() if m else str(ref).strip()


def generar_mocs_por_materia(indice: dict[str, Any] | None = None) -> list[Path]:
    """Genera/actualiza automáticamente MOCs por materia en Conocimiento/Materias/ con grafo Mermaid."""
    data = indice or (
        json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))
        if INDICE_SEMANTICO_JSON.exists()
        else construir_indice_semantico()
    )
    MATERIAS_DIR.mkdir(parents=True, exist_ok=True)

    por_materia: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for doc in data.get("documentos", []):
        mat = str(doc.get("materia") or "").strip()
        tipo = str(doc.get("tipo") or "")
        if not mat or mat == "Sin clasificar" or tipo not in ("concepto", "formula", "procedimiento", "ficha-libro"):
            continue
        bucket = por_materia.setdefault(mat, {"concepto": [], "formula": [], "procedimiento": [], "ficha-libro": []})
        bucket[tipo].append(doc)

    generados: list[Path] = []
    marker = "<!-- JADE:NOTAS_MANUALES -->"

    for materia, grupos in sorted(por_materia.items()):
        slug_mat = _slug_materia(materia)
        moc_path = MATERIAS_DIR / f"MOC-{slug_mat}.md"

        # Preservar notas manuales del usuario debajo del marcador si ya existía el MOC
        notas_manuales = ""
        if moc_path.is_file():
            prev_txt = moc_path.read_text(encoding="utf-8")
            if marker in prev_txt:
                notas_manuales = prev_txt.split(marker, 1)[1].strip()

        def _clave_orden_pagina(d: dict[str, Any]) -> tuple[int, int, str]:
            cp = str(d.get("capitulo_pagina") or "")
            m_cap = re.search(r"(?:cap\.?|unidad)\s*([0-9]+)", cp, re.IGNORECASE)
            m_pag = re.search(r"\bpp?\.\s*([0-9]+)", cp, re.IGNORECASE)
            m_pdf = re.search(r"pdf\s+p\.\s*([0-9]+)", cp, re.IGNORECASE)
            cap_n = int(m_cap.group(1)) if m_cap else 0
            pag_n = int(m_pag.group(1)) if m_pag else (int(m_pdf.group(1)) if m_pdf else 9999)
            return (cap_n, pag_n, d["slug"])

        conceptos = sorted(grupos["concepto"], key=_clave_orden_pagina)
        formulas = sorted(grupos["formula"], key=_clave_orden_pagina)
        procedimientos = sorted(grupos["procedimiento"], key=_clave_orden_pagina)
        libros = sorted(grupos["ficha-libro"], key=lambda d: d["slug"])
        nodos = conceptos + formulas + procedimientos

        niveles = [int(d.get("dominio_usuario") or 0) for d in nodos]
        prom_dom = round(sum(niveles) / len(niveles), 1) if niveles else 0.0
        estudiados = sum(1 for n in niveles if n > 0)

        lines = [
            "---",
            "tipo: moc",
            f"materia: {materia}",
            f'aliases: ["MOC {materia}", "{materia}"]',
            "estado_fuente: verificado",
            "---",
            "",
            f"# MOC — {materia}",
            "",
            f"> Mapa vivo autogenerado por JADE · **{len(conceptos)}** conceptos · **{len(formulas)}** fórmulas · **{len(procedimientos)}** procedimientos · Avance: **{estudiados}/{len(nodos)}** iniciados (dominio promedio `{prom_dom}/5`).",
            "",
        ]

        if libros:
            lines.append("## Libros de referencia")
            for lb in libros:
                lines.append(f"- [[{lb['slug']}]]")
            lines.append("")

        # Grafo Mermaid de prerrequisitos
        if nodos:
            lines.extend(["## Mapa de prerrequisitos", "```mermaid", "flowchart TD"])
            node_ids = {d["slug"]: f"N{i}" for i, d in enumerate(nodos, start=1)}
            for d in nodos:
                nid = node_ids[d["slug"]]
                dom = int(d.get("dominio_usuario") or 0)
                etiqueta = d["slug"].replace("-", " ")
                pref = "[F] " if d["tipo"] == "formula" else ("[P] " if d["tipo"] == "procedimiento" else "")
                lines.append(f'  {nid}["{pref}{etiqueta} ({dom}/5)"]')
            edges: list[str] = []
            for d in nodos:
                dst = node_ids[d["slug"]]
                for raw_pre in d.get("prerrequisitos") or []:
                    pre_slug = _limpiar_ref(raw_pre)
                    if pre_slug in node_ids:
                        edges.append(f"  {node_ids[pre_slug]} --> {dst}")
            lines.extend(edges)
            lines.extend(
                [
                    "  classDef dom fill:#14532d,stroke:#22c55e,color:#ffffff;",
                    "  classDef prog fill:#1e3a5f,stroke:#38bdf8,color:#ffffff;",
                    "  classDef pend fill:#18181b,stroke:#71717a,color:#e4e4e7;",
                ]
            )
            for d in nodos:
                dom = int(d.get("dominio_usuario") or 0)
                cls = "dom" if dom >= 4 else ("prog" if dom >= 1 else "pend")
                lines.append(f"  class {node_ids[d['slug']]} {cls};")
            lines.extend(["```", ""])

        def _tabla(titulo_sec: str, items: list[dict[str, Any]], incluir_ecs: bool = False) -> None:
            if not items:
                return
            lines.append(f"## {titulo_sec}")
            if incluir_ecs:
                lines.append("| Nota | Cap / Pág | Ecuaciones | Dominio | Próximo repaso |")
                lines.append("| :--- | :--- | :--- | :---: | :---: |")
            else:
                lines.append("| Nota | Cap / Pág | Dominio | Próximo repaso |")
                lines.append("| :--- | :--- | :---: | :---: |")
            for d in items:
                cap = d.get("capitulo_pagina") or "—"
                dom = f"{int(d.get('dominio_usuario') or 0)}/5"
                prox = d.get("proximo_repaso") or "—"
                if incluir_ecs:
                    ecs = ", ".join(d.get("ecuaciones")[:5]) or "—"
                    lines.append(f"| [[{d['slug']}]] | {cap} | {ecs} | {dom} | {prox} |")
                else:
                    lines.append(f"| [[{d['slug']}]] | {cap} | {dom} | {prox} |")
            lines.append("")

        _tabla("Conceptos", conceptos)
        _tabla("Fórmulas", formulas, incluir_ecs=True)
        _tabla("Procedimientos resueltos", procedimientos)

        try:
            import jade_sinapsis

            puentes_mat = jade_sinapsis.puentes_para_materia(materia)
        except Exception:
            puentes_mat = []
        if puentes_mat:
            lines.append("## Sinapsis con otras materias")
            for pm in puentes_mat[:8]:
                tipo_p = "Consolidada" if pm["explicita"] else "Latente"
                lines.append(
                    f"- **[[{pm['nodo_local']}]] ↔ [[{pm['nodo_remoto']}]]** *({pm['materia_remota']} · {tipo_p} · {pm['estado']})*: {pm['mecanismo']}"
                )
            lines.append("")

        lines.append("## Enlaces rápidos")
        lines.append(
            "- [[00-Indice|Índice general]] · [[MOC-Sinapsis|Red Sináptica]] · [[MOC-Personajes|Personajes]] · [[Glosario-y-Simbologia|Glosario]] · [[Erratas-de-Libros|Catálogo de erratas]] · [[JADE-Panel.base|Panel interactivo]]"
        )
        lines.append("")
        lines.append(marker)
        if notas_manuales:
            lines.append(notas_manuales)
            lines.append("")

        _escribir_si_cambio(moc_path, "\n".join(lines).rstrip() + "\n")
        generados.append(moc_path)

    # Limpiar MOCs de materias que quedaron vacías tras reclasificar una nota o libro
    nombres_validos = {p.name for p in generados} | {"MOC-Personajes.md", "MOC-Sinapsis.md"}
    for viejo_moc in MATERIAS_DIR.glob("MOC-*.md"):
        if viejo_moc.name not in nombres_validos:
            try:
                viejo_moc.unlink()
            except OSError:
                pass

    return generados


def generar_moc_personajes(indice: dict[str, Any] | None = None) -> Path | None:
    """Genera/actualiza automáticamente Conocimiento/Materias/MOC-Personajes.md."""
    data = indice or (
        json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))
        if INDICE_SEMANTICO_JSON.exists()
        else construir_indice_semantico()
    )
    personajes = [d for d in data.get("documentos", []) if str(d.get("tipo") or "") == "personaje"]
    if not personajes:
        return None

    MATERIAS_DIR.mkdir(parents=True, exist_ok=True)
    moc_path = MATERIAS_DIR / "MOC-Personajes.md"
    marker = "<!-- JADE:NOTAS_MANUALES -->"
    notas_manuales = ""
    if moc_path.is_file():
        prev_txt = moc_path.read_text(encoding="utf-8")
        if marker in prev_txt:
            notas_manuales = prev_txt.split(marker, 1)[1].strip()

    def _clave_epoca(d: dict[str, Any]) -> tuple[int, str]:
        ep = str(d.get("epoca") or "")
        m = re.search(r"(\d{3,4})", ep)
        if m:
            yr = int(m.group(1))
            if "a.C." in ep or "a.c." in ep.lower():
                yr = -yr
            return (yr, d["slug"])
        if "Siglo V" in ep:
            return (450, d["slug"])
        return (9999, d["slug"])

    personajes.sort(key=_clave_epoca)
    lines = [
        "---",
        "tipo: moc",
        "materia: Historia de la Ciencia",
        'aliases: ["MOC Personajes", "Personajes Emblemáticos", "Referentes Históricos"]',
        "estado_fuente: verificado",
        "---",
        "",
        "# MOC — Personajes Emblemáticos",
        "",
        f"> Mapa vivo autogenerado por JADE · **{len(personajes)}** referentes históricos y científicos vinculados a tus libros y conceptos.",
        "",
        "## Índice cronológico",
        "| Personaje | Época | Áreas | Libro fuente |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for p in personajes:
        ep = p.get("epoca") or "—"
        areas = ", ".join(p.get("areas") or []) or "—"
        fuente = p.get("fuente_libro") or "—"
        lines.append(f"| [[{p['slug']}]] | {ep} | {areas} | {fuente} |")

    lines.extend(
        [
            "",
            "## Enlaces rápidos",
            "- [[00-Indice|Índice general]] · [[MOC-Resistencia-de-Materiales|Resistencia de Materiales]] · [[MOC-Calculo-Diferencial|Cálculo Diferencial]] · [[Glosario-y-Simbologia|Glosario]] · [[JADE-Panel.base|Panel interactivo]]",
            "",
            marker,
        ]
    )
    if notas_manuales:
        lines.extend([notas_manuales, ""])

    _escribir_si_cambio(moc_path, "\n".join(lines).rstrip() + "\n")
    return moc_path


def sincronizar_indice_maestro(mocs: list[Path]) -> bool:
    """Garantiza que todo MOC vigente y toda ficha de libro estén enlazados en 00-Indice.md (sin enlaces obsoletos)."""
    if not INDICE_MD.is_file():
        return False
    txt = INDICE_MD.read_text(encoding="utf-8")
    stems_moc_vigentes = {mp.stem for mp in mocs}
    lineas_filtradas = [
        ln
        for ln in txt.splitlines()
        if not (
            re.match(r"^\s*-\s*\[\[MOC-([A-Za-z0-9-]+)", ln)
            and re.match(r"^\s*-\s*\[\[(MOC-[A-Za-z0-9-]+)", ln).group(1) not in stems_moc_vigentes  # type: ignore[union-attr]
        )
    ]
    nuevo = "\n".join(lineas_filtradas) + ("\n" if txt.endswith("\n") else "")

    for mp in sorted(mocs, key=lambda x: x.name):
        stem = mp.stem
        if f"[[{stem}" not in nuevo and "## Panel Central y Mapas de Contenido (MOCs)" in nuevo:
            etiqueta = stem.replace("MOC-", "").replace("-", " ")
            linea_moc = f"- [[{stem}|MOC — {etiqueta}]] — Mapa vivo autogenerado por JADE."
            nuevo = nuevo.replace(
                "## Panel Central y Mapas de Contenido (MOCs)\n",
                f"## Panel Central y Mapas de Contenido (MOCs)\n{linea_moc}\n",
                1,
            )

    if LIBROS_VAULT_DIR.is_dir():
        for fp in sorted(LIBROS_VAULT_DIR.glob("*.md")):
            stem_l = fp.stem
            if f"[[{stem_l}" not in nuevo and "## Libros registrados" in nuevo:
                meta_l, _ = parse_frontmatter(fp.read_text(encoding="utf-8"))
                aut = str(meta_l.get("autores") or stem_l)
                mat = str(meta_l.get("materia") or "General")
                fmt = "PDF local" if str(meta_l.get("formato") or "").lower() == "pdf" else "Físico"
                linea_lib = f"- [[{stem_l}|{aut}]] *({fmt} — {mat})*"
                nuevo = nuevo.replace("## Libros registrados\n", f"## Libros registrados\n{linea_lib}\n", 1)

    return _escribir_si_cambio(INDICE_MD, nuevo)


def sincronizar_artefactos_boveda() -> dict[str, Any]:
    """Regenera incrementalmente en una sola llamada: RAG v3, SQLite FTS5, PDFs, Sinapsis, JADE-Panel.base, Erratas y MOCs."""
    PROCEDIMIENTOS_DIR.mkdir(parents=True, exist_ok=True)
    ESQUEMAS_VAULT_DIR.mkdir(parents=True, exist_ok=True)
    MATERIAS_DIR.mkdir(parents=True, exist_ok=True)
    PLANTILLAS_VAULT_DIR.mkdir(parents=True, exist_ok=True)

    pdf_stats: dict[str, Any] = {}
    try:
        import jade_vectores_pdf

        pdf_stats = jade_vectores_pdf.sincronizar_pdfs_sqlite()
    except Exception:
        pdf_stats = {}

    idx = construir_indice_semantico()
    base = generar_obsidian_base()
    erratas_path = generar_erratas_md(idx)
    mocs = generar_mocs_por_materia(idx)
    moc_pers = generar_moc_personajes(idx)
    if moc_pers is not None:
        mocs.append(moc_pers)
    try:
        import jade_sinapsis

        moc_sin = jade_sinapsis.generar_moc_sinapsis(indice=idx)
        mocs.append(moc_sin)
    except Exception:
        pass
    sincronizar_indice_maestro(mocs)
    # Reconstruir índice incremental (solo reparsea MOCs/Erratas si su contenido cambió realmente)
    idx_final = construir_indice_semantico()
    return {
        "total_documentos": idx_final["total_documentos"],
        "schema_version": idx_final["schema_version"],
        "archivos_reparseados": idx.get("archivos_reparseados", 0) + idx_final.get("archivos_reparseados", 0),
        "archivos_reutilizados": idx_final.get("archivos_reutilizados", 0),
        "base": base.name,
        "erratas": erratas_path.name,
        "mocs": [m.name for m in mocs],
        "pdfs_sqlite": pdf_stats,
    }


def _raiz_simple_es(tok: str) -> str:
    """Stemming ligero y determinista en español para plurales frecuentes."""
    if len(tok) <= 4:
        return tok
    if tok.endswith("iones") and len(tok) > 6:
        return tok[:-2]  # ecuaciones -> ecuacion
    if tok.endswith("ces") and len(tok) > 5:
        return tok[:-3] + "z"  # matrices -> matriz
    if tok.endswith("es") and len(tok) > 5 and tok[-3] in "rlnzd":
        return tok[:-2]  # invariantes -> invariante (no), desigualdades -> desigualdad
    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _match_token(tok: str, blob: str) -> int:
    """Devuelve 2 si hay coincidencia de palabra completa, 1 si coincide raíz/subcadena, 0 si no."""
    if not tok or not blob:
        return 0
    if re.search(rf"(?<![a-z0-9_]){re.escape(tok)}(?![a-z0-9_])", blob):
        return 2
    if tok in blob:
        return 1
    stem = _raiz_simple_es(tok)
    if stem != tok and len(stem) >= 4 and stem in blob:
        return 1
    return 0


def buscar_en_indice(
    query: str,
    limite: int = 8,
    tipo: str | None = None,
    materia: str | None = None,
    libro: str | None = None,
    solo_formulas: bool = False,
    incluir_sinapsis: bool = True,
    incluir_pdf: str | bool = "auto",
    solo_estudiado: bool = False,
) -> list[dict[str, Any]]:
    """Búsqueda híbrida RAG local v4: Léxica/Matemática + SQLite FTS5 BM25 + Semántica LSA + Grafo 1-Hop + Biblioteca PDF."""
    if _indice_necesita_reconstruccion():
        construir_indice_semantico()
    data = json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))

    raw_q = query.strip()
    if not raw_q:
        return []

    target_pages = {int(m.group(1)) for m in _PAT_QUERY_PAGE.finditer(raw_q)}
    target_eqs = set(_PAT_QUERY_EQ.findall(raw_q))
    q_sin_page = _PAT_QUERY_PAGE.sub(" ", raw_q)

    q_norm = normalizar_texto_busqueda(q_sin_page)
    q_math = normalizar_math_para_busqueda(raw_q)

    # Extraer tokens de texto (sin stopwords) y tokens matemáticos
    raw_words = [w for w in re.findall(r"[a-z0-9_]+(?:\.[0-9]+)?", q_norm) if w]
    text_tokens = [w for w in raw_words if w not in _STOPWORDS_ES and (len(w) >= 2 or w.isdigit())]
    if not text_tokens and raw_words:
        text_tokens = raw_words

    math_tokens = [
        t
        for t in re.findall(r"[a-z0-9_^]+", q_math)
        if t not in _STOPWORDS_ES and (len(t) >= 2 or "_" in t or "^" in t)
    ]
    # Unificar preservando orden
    all_tokens = list(dict.fromkeys(text_tokens + [t for t in math_tokens if t not in text_tokens]))
    if not all_tokens and target_pages:
        all_tokens = [str(p) for p in sorted(target_pages)]

    has_math_intent = (
        solo_formulas
        or any(ch in raw_q for ch in ("\\", "_", "^", "σ", "Δ", "∂", "α", "π", "∞", "√", "≤", "≥", "∈", "="))
        or bool(target_eqs)
    )

    filtro_tipo = normalizar_texto_busqueda(tipo) if tipo else None
    filtro_materia = normalizar_texto_busqueda(materia) if materia else None
    filtro_libro = normalizar_texto_busqueda(libro) if libro else None

    # Señal 1b: SQLite FTS5 BM25 sobre secciones
    fts_bonus_by_slug: dict[str, float] = {}
    for fh in consultar_fts_sqlite(raw_q, limite=24):
        s_slug = fh["slug"]
        bm_bonus = min(6.0, max(1.0, abs(float(fh.get("bm25", 0.0))) * 0.85))
        if bm_bonus > fts_bonus_by_slug.get(s_slug, 0.0):
            fts_bonus_by_slug[s_slug] = bm_bonus

    # Señal 2: Similitud semántica vectorial local LSA/SVD (captura paráfrasis físicas sin palabra exacta)
    lsa_sims: dict[str, float] = {}
    if not has_math_intent or len(text_tokens) >= 2:
        try:
            import jade_vectores_pdf

            lsa_sims = jade_vectores_pdf.consultar_similitud_lsa(raw_q, data, top_k=16)
        except Exception:
            lsa_sims = {}

    # Mapa de frontera co-evolutiva (página actual estudiada con Yeltsin por cada libro)
    frontera_libro: dict[str, int] = {}
    if LIBROS_VAULT_DIR.is_dir():
        for fp in LIBROS_VAULT_DIR.glob("*.md"):
            fmeta, _ = parse_frontmatter(fp.read_text(encoding="utf-8"))
            if fmeta:
                p_est = fmeta.get("pagina_actual_estudio")
                frontera_libro[fp.stem] = int(p_est) if isinstance(p_est, int) else 0

    scored: list[tuple[float, dict[str, Any]]] = []
    docs_by_slug = {d["slug"]: d for d in data.get("documentos", [])}
    for doc in data.get("documentos", []):
        doc_tipo_norm = normalizar_texto_busqueda(str(doc.get("tipo", "")))
        doc_mat_norm = normalizar_texto_busqueda(str(doc.get("materia", "")))
        doc_lib_norm = normalizar_texto_busqueda(f"{doc.get('slug', '')} {doc.get('fuente_libro', '')}")

        if filtro_tipo and filtro_tipo not in doc_tipo_norm:
            continue
        if filtro_materia and filtro_materia not in doc_mat_norm:
            continue
        if filtro_libro and filtro_libro not in doc_lib_norm:
            continue
        if solo_formulas and not doc.get("formulas") and doc_tipo_norm != "formula":
            continue

        blob_slug = normalizar_texto_busqueda(doc["slug"].replace("-", " "))
        blob_aliases = normalizar_texto_busqueda(" ".join(doc.get("aliases", [])))
        blob_meta = normalizar_texto_busqueda(
            " ".join(
                [
                    str(doc.get("materia", "")),
                    str(doc.get("fuente_libro", "")),
                    str(doc.get("capitulo_pagina", "")),
                    " ".join(doc.get("palabras_clave", [])),
                    " ".join(doc.get("ecuaciones", [])),
                ]
            )
        )
        blob_extracto = normalizar_texto_busqueda(doc.get("extracto", ""))
        doc_eqs = set(doc.get("ecuaciones", []))

        score = 0.0
        matched_tokens: set[str] = set()
        matched_headings: list[dict[str, Any]] = []
        matched_sections: list[tuple[float, dict[str, Any]]] = []
        matched_formulas: list[dict[str, Any]] = []

        # 1. Coincidencia exacta de número de ecuación (ej. "4.7", "5.8")
        for eq in target_eqs:
            if eq in doc_eqs:
                score += 14.0
                matched_tokens.add(eq)

        # 2. Frase exacta normalizada (slug, aliases o metadatos)
        if len(q_norm) >= 3:
            if q_norm in blob_slug:
                score += 12.0
            elif blob_aliases and q_norm in blob_aliases:
                score += 11.0
            elif len(q_norm) >= 4 and q_norm in blob_meta:
                score += 9.0

        # 3. Coincidencia por tokens en slug, aliases, metadatos, encabezados y extracto
        for tok in all_tokens:
            m_slug = _match_token(tok, blob_slug)
            if m_slug:
                score += 8.0 if m_slug == 2 else 5.0
                matched_tokens.add(tok)

            if blob_aliases:
                m_alias = _match_token(tok, blob_aliases)
                if m_alias:
                    score += 7.5 if m_alias == 2 else 4.5
                    matched_tokens.add(tok)

            m_meta = _match_token(tok, blob_meta)
            if m_meta:
                score += 5.5 if m_meta == 2 else 3.5
                matched_tokens.add(tok)

            if _match_token(tok, blob_extracto):
                score += 2.0
                matched_tokens.add(tok)

        heading_score_total = 0.0
        for h in doc.get("titulos", []):
            h_norm = normalizar_texto_busqueda(h["texto"])
            h_hits = sum(1 for tok in all_tokens if _match_token(tok, h_norm))
            if h_hits:
                heading_score_total += 4.5 * h_hits
                for tok in all_tokens:
                    if _match_token(tok, h_norm):
                        matched_tokens.add(tok)
                matched_headings.append(h)
        score += min(14.0, heading_score_total)

        # 4. Búsqueda en secciones completas (incluye páginas de Contenido/ y cuerpo completo)
        for sec in doc.get("secciones", []):
            sec_norm = sec.get("texto_norm", "")
            sec_raw = sec.get("texto", "")
            sec_score = 0.0
            sec_pags = set(sec.get("pagina") or [])
            if target_pages and (target_pages & sec_pags):
                sec_score += 14.0
            for eq in target_eqs:
                if f"({eq})" in sec_raw or f"ec. {eq}" in sec_norm or f"ecs. {eq}" in sec_norm or re.search(rf"(?<![0-9]){re.escape(eq)}(?![0-9])", sec_raw):
                    sec_score += 14.0
            for tok in all_tokens:
                m_sec = _match_token(tok, sec_norm)
                if m_sec:
                    sec_score += 3.2 if m_sec == 2 else 2.0
                    matched_tokens.add(tok)
            if len(q_norm) >= 4 and q_norm in sec_norm:
                sec_score += 7.0
            if sec_score > 0:
                matched_sections.append(
                    (
                        sec_score,
                        {
                            "titulo": sec["titulo"],
                            "linea_inicio": sec["linea_inicio"],
                            "linea_fin": sec["linea_fin"],
                            "pagina": sec.get("pagina") or [],
                            "snippet": sec.get("texto", "")[:220],
                        },
                    )
                )

        if matched_sections:
            matched_sections.sort(key=lambda x: (-x[0], x[1]["linea_inicio"]))
            # Tomar la mejor sección + contribución acotada de las siguientes para evitar sesgo por archivos gigantes
            score += matched_sections[0][0]
            if len(matched_sections) > 1:
                score += min(4.0, 0.25 * sum(s for s, _ in matched_sections[1:4]))

        # 5. Búsqueda en fórmulas LaTeX/Unicode
        for fm in doc.get("formulas", []):
            fm_norm = fm.get("norm", "")
            fm_hits = 0
            if target_eqs and fm.get("numero_ec") and any(eq in str(fm["numero_ec"]) for eq in target_eqs):
                fm_hits += 3
            if len(q_math) >= 3 and q_math in fm_norm:
                fm_hits += 3
            for tok in math_tokens:
                if _match_token(tok, fm_norm):
                    fm_hits += 1
                    matched_tokens.add(tok)
            if fm_hits:
                matched_formulas.append(
                    {
                        "linea": fm["linea"],
                        "tipo": fm["tipo"],
                        "numero_ec": fm.get("numero_ec"),
                        "latex": fm["latex"][:180],
                    }
                )
        if matched_formulas:
            bonus_f = 9.0 if has_math_intent else 4.0
            score += min(16.0, bonus_f + 1.5 * min(len(matched_formulas), 4))

        # 6. Búsqueda en entradas del Glosario-y-Simbologia
        if doc.get("glosario_entradas"):
            glos_hits = []
            for ent in doc["glosario_entradas"]:
                en = ent.get("norm", "")
                eh = sum(1 for tok in all_tokens if _match_token(tok, en))
                if len(q_math) >= 2 and q_math in en:
                    eh += 2
                if eh:
                    glos_hits.append((eh, ent))
                    for tok in all_tokens:
                        if _match_token(tok, en):
                            matched_tokens.add(tok)
            if glos_hits:
                glos_hits.sort(key=lambda x: (-x[0], x[1]["linea"]))
                score += min(14.0, 6.0 + 2.5 * glos_hits[0][0])
                for _, ent in glos_hits[:3]:
                    matched_sections.append(
                        (
                            10.0,
                            {
                                "titulo": f"Glosario: {ent['termino']}",
                                "linea_inicio": ent["linea"],
                                "linea_fin": ent["linea"],
                                "pagina": [],
                                "snippet": f"{ent['termino']} — {ent['significado']} ({ent['fuente']})",
                            },
                        )
                    )

        # 7. Erratas registradas
        if "errata" in q_norm or "erratas" in q_norm:
            if doc.get("erratas"):
                score += min(12.0, 6.0 + 1.5 * len(doc["erratas"]))
                matched_tokens.add("errata")
                for er in doc["erratas"][:3]:
                    matched_sections.append(
                        (
                            9.0,
                            {
                                "titulo": f"Errata (L{er['linea']})",
                                "linea_inicio": er["linea"],
                                "linea_fin": er["linea"],
                                "pagina": [],
                                "snippet": er["texto"],
                            },
                        )
                    )

        # 8. Si pidió página específica (ej. "Castillo p. 15"), premiar cuando además coincide el libro/tema
        if target_pages:
            doc_pags = set(doc.get("paginas_archivadas") or [])
            cap_pags = set(_paginas_en_encabezado(str(doc.get("capitulo_pagina", ""))))
            if target_pages & (doc_pags | cap_pags):
                # Si además hubo coincidencia de otro token (ej. "castillo"), gran impulso
                score += 12.0 if matched_tokens else 4.0

        # 9. Fusión híbrida: SQLite FTS5 BM25 + Similitud Vectorial Semántica LSA + Prioridad Atómica
        slug_actual = doc["slug"]
        es_nota_atomica = str(doc.get("tipo") or "") in ("concepto", "formula", "procedimiento")
        if slug_actual in fts_bonus_by_slug:
            score += fts_bonus_by_slug[slug_actual]
        sim_sem = lsa_sims.get(slug_actual, 0.0)
        if sim_sem >= 0.22:
            peso_lsa = 22.0 if es_nota_atomica else 13.0
            score += round(peso_lsa * sim_sem, 2)
        if es_nota_atomica and not target_pages and (score > 0):
            score += 4.5

        if score <= 0:
            continue

        # Multiplicador por cobertura de tokens de la consulta (sin castigar aciertos puramente semánticos)
        denom = max(1, len(all_tokens))
        coverage = len(matched_tokens & set(all_tokens)) / denom
        factor_cov = (0.65 + 0.70 * coverage) if matched_tokens else 0.92
        final_score = round(score * factor_cov, 2)

        # Clasificar estado epistémico respecto al avance real de Yeltsin ("Aprender Conmigo")
        dom_val = int(doc.get("dominio_usuario") or 0)
        tipo_raw = str(doc.get("tipo") or "")
        fuente_clean = _limpiar_ref(str(doc.get("fuente_libro") or ""))
        if tipo_raw in ("concepto", "formula", "procedimiento"):
            if dom_val >= 3:
                est_epistemico = "dominado"
            elif dom_val >= 1:
                est_epistemico = "en_progreso"
            else:
                est_epistemico = "archivado_pendiente"
        elif tipo_raw in ("contenido-libro", "archivo-libro-fisico"):
            pag_est_lib = frontera_libro.get(fuente_clean, 0)
            pags_hit = [
                p
                for _, sc_item in matched_sections[:2]
                for p in (sc_item.get("pagina") or [])
            ] or list(doc.get("paginas_archivadas") or [])
            min_pag = min(pags_hit) if pags_hit else 999999
            est_epistemico = "estudiado" if (pag_est_lib > 0 and min_pag <= pag_est_lib) else "archivado_pendiente"
        elif tipo_raw == "ficha-libro":
            est_epistemico = "en_progreso" if frontera_libro.get(slug_actual, 0) > 0 else "biblioteca_no_cursada"
        else:
            est_epistemico = "referencia_boveda"

        if solo_estudiado and (
            est_epistemico in ("archivado_pendiente", "biblioteca_no_cursada")
            or tipo_raw in ("moc", "erratas", "indice")
        ):
            continue

        # Deduplicar encabezados y secciones
        seen_hl: set[int] = set()
        uniq_headings = []
        for h in matched_headings:
            if h["linea"] not in seen_hl:
                seen_hl.add(h["linea"])
                uniq_headings.append({"linea": h["linea"], "texto": h["texto"]})

        matched_sections.sort(key=lambda x: (-x[0], x[1]["linea_inicio"]))
        seen_sec: set[tuple[int, str]] = set()
        top_secs = []
        for _, sec_obj in matched_sections:
            key = (sec_obj["linea_inicio"], sec_obj["titulo"])
            if key not in seen_sec:
                seen_sec.add(key)
                top_secs.append(sec_obj)
            if len(top_secs) >= 3:
                break
        if not top_secs and doc.get("secciones"):
            s0 = doc["secciones"][0]
            top_secs = [
                {
                    "titulo": s0["titulo"],
                    "linea_inicio": s0["linea_inicio"],
                    "linea_fin": s0["linea_fin"],
                    "pagina": s0.get("pagina") or [],
                    "snippet": s0.get("texto", "")[:220],
                }
            ]

        partes_cita = ["Bóveda", fuente_clean or slug_actual]
        if doc.get("capitulo_pagina"):
            partes_cita.append(str(doc["capitulo_pagina"]))
        partes_cita.append(f"Dominio {dom_val}/5 ({est_epistemico})")
        cita_trazable = "[" + " · ".join(partes_cita) + "]"

        scored.append(
            (
                final_score,
                {
                    "slug": slug_actual,
                    "ruta": doc["ruta"],
                    "tipo": doc["tipo"],
                    "materia": doc["materia"],
                    "capitulo_pagina": doc["capitulo_pagina"],
                    "dominio_usuario": dom_val,
                    "estado_epistemico": est_epistemico,
                    "cita_trazable": cita_trazable,
                    "similitud_semantica": round(sim_sem, 3),
                    "score": final_score,
                    "coincidencias_titulo": uniq_headings[:4],
                    "secciones_relevantes": top_secs,
                    "formulas_coincidentes": matched_formulas[:4],
                    "extracto": doc["extracto"],
                },
            )
        )

    scored.sort(key=lambda x: (-x[0], x[1]["slug"]))
    resultados = [item for _, item in scored[:limite]]

    # Expansión sináptica 1-hop (GraphRAG ligero) para empaquetar prerrequisitos, fórmulas y puentes entre materias
    if incluir_sinapsis and resultados:
        try:
            import jade_sinapsis

            red_sin = jade_sinapsis.construir_red_sinaptica(indice=data)
            for item in resultados:
                ctx_s = jade_sinapsis.contexto_sinaptico_nodo(item["slug"], red=red_sin, max_vecinos=4)
                if ctx_s:
                    item["contexto_sinaptico"] = ctx_s
                raw_doc = docs_by_slug.get(item["slug"]) or {}
                if raw_doc.get("erratas"):
                    item["erratas_asociadas"] = raw_doc["erratas"][:2]
        except Exception:
            pass

    # Integración con libros PDF indexados en SQLite (sin duplicar texto en Obsidian)
    consultar_pdf = (
        incluir_pdf is True
        or (
            incluir_pdf == "auto"
            and not solo_formulas
            and (len(resultados) < 3 or bool(filtro_libro))
            and filtro_tipo in (None, "pagina-pdf", "contenido-libro")
        )
    )
    if consultar_pdf:
        try:
            import jade_vectores_pdf

            cupo_pdf = max(2, limite - len(resultados)) if incluir_pdf == "auto" else max(3, limite // 2)
            pdf_hits = jade_vectores_pdf.buscar_en_pdfs_sqlite(
                raw_q,
                limite=cupo_pdf,
                materia=materia,
                libro=libro,
                solo_estudiado=solo_estudiado,
            )
            resultados.extend(pdf_hits)
            resultados.sort(key=lambda x: (-float(x.get("score", 0.0)), str(x.get("slug", ""))))
            resultados = resultados[:limite]
        except Exception:
            pass

    return resultados


_GREEK_PHYSICS_SYMBOLS = frozenset(
    {
        "alpha",
        "beta",
        "gamma",
        "delta",
        "Delta",
        "epsilon",
        "theta",
        "lambda",
        "mu",
        "nu",
        "pi",
        "rho",
        "sigma",
        "Sigma",
        "tau",
        "phi",
        "psi",
        "omega",
        "Omega",
    }
)


def _detectar_simbolos_sin_glosario() -> list[str]:
    """Detecta símbolos griegos usados en Formulas/ que todavía no están registrados en Glosario-y-Simbologia.md."""
    if not FORMULAS_DIR.exists() or not GLOSARIO_MD.exists():
        return []
    glos_txt = GLOSARIO_MD.read_text(encoding="utf-8")
    glos_syms = set(re.findall(r"\\([A-Za-z]+)", glos_txt))
    faltantes: set[str] = set()
    for p in FORMULAS_DIR.rglob("*.md"):
        txt = p.read_text(encoding="utf-8")
        for fm in extraer_formulas_markdown(txt):
            for sym in re.findall(r"\\([A-Za-z]+)", fm["latex"]):
                if sym in _GREEK_PHYSICS_SYMBOLS and sym not in glos_syms:
                    faltantes.add(f"\\{sym}")
    return sorted(faltantes)


def auditar_boveda(estricto: bool = False) -> dict[str, Any]:
    """Ejecuta auditoría determinista completa sobre metadatos, enlaces, LaTeX, huérfanos y portabilidad."""
    md_files = [p for p in VAULT_ROOT.rglob("*.md") if not _es_plantilla(p) and ".obsidian" not in p.parts and ".trash" not in p.parts]
    stems = {p.stem for p in md_files}
    asset_files = [p for p in ASSETS_VAULT_DIR.rglob("*") if p.is_file()] if ASSETS_VAULT_DIR.exists() else []
    asset_names = {p.name for p in asset_files}
    base_names = {p.name for p in CONOCIMIENTO_DIR.glob("*.base")} if CONOCIMIENTO_DIR.exists() else set()
    valid_non_md = asset_names | base_names

    index_txt = INDICE_MD.read_text(encoding="utf-8") if INDICE_MD.exists() else ""
    indexed_links = set(re.findall(r"\[\[([^\]|#]+)", index_txt))
    if MATERIAS_DIR.exists():
        for moc in MATERIAS_DIR.glob("MOC-*.md"):
            indexed_links.update(re.findall(r"\[\[([^\]|#]+)", moc.read_text(encoding="utf-8")))

    broken_links: list[dict[str, str]] = []
    missing_yaml_fields: list[dict[str, Any]] = []
    unindexed: list[str] = []
    non_portable_urls: list[dict[str, str]] = []
    oversized_folders: list[dict[str, Any]] = []
    warnings: list[str] = []

    referenced_assets: set[str] = set()
    incoming_knowledge: dict[str, set[str]] = {p.stem: set() for p in md_files}

    req_knowledge = set(KNOWLEDGE_YAML_ORDER) - {"fecha"}
    req_contenido = {"tipo", "materia", "fuente_libro", "estado_fuente"}
    for p in sorted(md_files):
        rel = str(p.relative_to(VAULT_ROOT)).replace("\\", "/")
        txt = p.read_text(encoding="utf-8")
        meta, _body = parse_frontmatter(txt)

        if "Personajes" in p.parts:
            faltan = sorted(set(PERSONAJE_YAML_ORDER) - set(meta.keys()))
            if faltan:
                missing_yaml_fields.append({"archivo": rel, "faltan": faltan})
        elif any(seg in p.parts for seg in ("Conceptos", "Formulas", "Procedimientos")):
            faltan = sorted(req_knowledge - set(meta.keys()))
            if faltan:
                missing_yaml_fields.append({"archivo": rel, "faltan": faltan})
        elif CONTENIDO_DIR in p.parents:
            faltan = sorted(req_contenido - set(meta.keys()))
            if faltan:
                missing_yaml_fields.append({"archivo": rel, "faltan": faltan})
        elif p.parent == LIBROS_VAULT_DIR and not meta:
            warnings.append(f"Ficha de libro sin frontmatter YAML estructurado: {rel}")
        elif p in (INDICE_MD, GLOSARIO_MD) and not meta:
            warnings.append(f"Nota clave sin frontmatter YAML estructurado: {rel}")

        if p.stem not in indexed_links and p != INDICE_MD and p.parent.name != "Usuario":
            unindexed.append(rel)

        es_nota_autogenerada = (
            p == INDICE_MD
            or p.parent.name == "Usuario"
            or p.parent == MATERIAS_DIR
            or p == ERRATAS_MD
        )
        for bang, tgt in _PAT_WIKILINK.findall(txt):
            if tgt in asset_names:
                referenced_assets.add(tgt)
            if not es_nota_autogenerada and tgt in incoming_knowledge and tgt != p.stem:
                incoming_knowledge[tgt].add(p.stem)
            if bang == "!":
                if tgt not in valid_non_md and tgt not in stems:
                    broken_links.append({"archivo": rel, "enlace": f"![[{tgt}]]"})
            else:
                if tgt not in stems and tgt not in valid_non_md:
                    broken_links.append({"archivo": rel, "enlace": f"[[{tgt}]]"})

        for m in _PAT_FILE_URL.findall(txt):
            non_portable_urls.append({"archivo": rel, "url": m})

        if "Unitful" in txt:
            warnings.append(f"Referencia a paquete Julia no instalado ('Unitful') en {rel}")

    unused_assets = sorted(
        str(p.relative_to(VAULT_ROOT)).replace("\\", "/")
        for p in asset_files
        if p.name not in referenced_assets
    )
    for ua in unused_assets:
        warnings.append(f"Recurso en Assets sin enlazar en ninguna nota: {ua}")

    orphan_notes = sorted(
        str(p.relative_to(VAULT_ROOT)).replace("\\", "/")
        for p in md_files
        if any(seg in p.parts for seg in ("Conceptos", "Formulas", "Procedimientos"))
        and len(incoming_knowledge.get(p.stem, set())) == 0
    )
    for on in orphan_notes:
        warnings.append(f"Nota de conocimiento sin enlaces entrantes desde otras notas: {on}")

    simbolos_sin_glosario = _detectar_simbolos_sin_glosario()
    if simbolos_sin_glosario:
        warnings.append(f"Símbolos usados en Formulas/ ausentes en Glosario-y-Simbologia.md: {', '.join(simbolos_sin_glosario)}")

    # Cobertura integral por materia: verificar presencia en Glosario-y-Simbologia.md y en Formulas/
    glosario_norm = normalizar_texto_busqueda(GLOSARIO_MD.read_text(encoding="utf-8")) if GLOSARIO_MD.is_file() else ""
    materias_conceptos: set[str] = set()
    materias_formulas: set[str] = set()
    for p in md_files:
        if any(seg in p.parts for seg in ("Conceptos", "Formulas")):
            m_meta, _ = parse_frontmatter(p.read_text(encoding="utf-8"))
            mat = str(m_meta.get("materia") or "").strip()
            if mat and mat != "Sin clasificar":
                if "Conceptos" in p.parts:
                    materias_conceptos.add(mat)
                elif "Formulas" in p.parts:
                    materias_formulas.add(mat)
    for mat in sorted(materias_conceptos):
        if normalizar_texto_busqueda(mat) not in glosario_norm:
            warnings.append(f"Materia '{mat}' sin sección en Glosario-y-Simbologia.md.")
        if mat not in materias_formulas:
            warnings.append(f"Materia '{mat}' tiene notas en Conceptos/ pero 0 fichas en Formulas/.")

    for folder in CONOCIMIENTO_DIR.rglob("*"):
        if folder.is_dir() and not _es_plantilla(folder):
            direct_mds = [x for x in folder.iterdir() if x.is_file() and x.suffix == ".md"]
            if len(direct_mds) > 15:
                oversized_folders.append({"carpeta": str(folder.relative_to(VAULT_ROOT)), "archivos": len(direct_mds)})

    missing_dirs = [
        str(d.relative_to(VAULT_ROOT))
        for d in (PROCEDIMIENTOS_DIR, ESQUEMAS_VAULT_DIR, MATERIAS_DIR, PLANTILLAS_VAULT_DIR)
        if not d.exists()
    ]
    latex_errors = auditar_latex_boveda(VAULT_ROOT)

    if _indice_necesita_reconstruccion():
        warnings.append("_indice_semantico.json desactualizado respecto a notas en Conocimiento/ (ejecutar --construir).")

    return {
        "total_md": len(md_files),
        "broken_links": broken_links,
        "missing_yaml_fields": missing_yaml_fields,
        "unindexed": unindexed,
        "non_portable_urls": non_portable_urls,
        "oversized_folders": oversized_folders,
        "missing_dirs": missing_dirs,
        "latex_errors": latex_errors,
        "unused_assets": unused_assets,
        "orphan_notes": orphan_notes,
        "simbolos_sin_glosario": simbolos_sin_glosario,
        "warnings": warnings,
        "ok": not any(
            [
                broken_links,
                missing_yaml_fields,
                unindexed,
                non_portable_urls,
                oversized_folders,
                missing_dirs,
                latex_errors,
                *(
                    [unused_assets, orphan_notes, simbolos_sin_glosario, warnings]
                    if estricto
                    else []
                ),
            ]
        ),
    }


def main() -> int:
    asegurar_utf8_stdio()
    parser = argparse.ArgumentParser(description="Indexador RAG local v2 y auditor determinista de Obsidian JADE.")
    parser.add_argument("--normalizar-yaml", action="store_true", help="Unifica el esquema YAML en Conocimiento/.")
    parser.add_argument("--construir", action="store_true", help="Regenera _indice_semantico.json v2 y JADE-Panel.base.")
    parser.add_argument("--buscar", help="Busca notas, secciones, páginas, símbolos o ecuaciones en el índice.")
    parser.add_argument("--tipo", help="Filtra búsqueda por tipo (concepto, formula, contenido-libro, glosario, etc.).")
    parser.add_argument("--materia", help="Filtra búsqueda por materia (ej. Resistencia, Calculo).")
    parser.add_argument("--libro", help="Filtra búsqueda por libro fuente (ej. Castillo, Zill).")
    parser.add_argument("--solo-formulas", action="store_true", help="Restringe resultados a notas con fórmulas.")
    parser.add_argument("--incluir-pdf", action="store_true", help="Incluye siempre páginas de libros PDF indexados en SQLite.")
    parser.add_argument("--solo-boveda", action="store_true", help="Excluye resultados directos de PDFs locales.")
    parser.add_argument("--solo-estudiado", action="store_true", help="Filtra solo temas/páginas dentro de la frontera estudiada con Yeltsin.")
    parser.add_argument("--sin-sinapsis", action="store_true", help="Omite la expansión 1-hop del grafo sináptico en resultados.")
    parser.add_argument("--limite", type=int, default=8, help="Máximo de resultados a devolver (defecto 8).")
    parser.add_argument("--auditar", action="store_true", help="Ejecuta auditoría completa de integridad y LaTeX.")
    parser.add_argument("--estricto", action="store_true", help="Con --auditar, exige 0 notas huérfanas y 0 warnings.")
    args = parser.parse_args()

    if args.normalizar_yaml:
        mods = normalizar_yaml_boveda()
        print(f"YAML normalizado en {len(mods)} archivo(s).")

    if args.construir:
        res = sincronizar_artefactos_boveda()
        print(
            f"Bóveda sincronizada: índice RAG v{res['schema_version']} ({res['total_documentos']} docs, "
            f"{res['archivos_reparseados']} reparseados, {res['archivos_reutilizados']} en caché O(1)), "
            f"{res['base']}, {res['erratas']} y {len(res['mocs'])} MOC(s) ({', '.join(res['mocs'])})."
        )

    if args.buscar:
        modo_pdf: str | bool = False if args.solo_boveda else (True if args.incluir_pdf else "auto")
        hits = buscar_en_indice(
            args.buscar,
            limite=args.limite,
            tipo=args.tipo,
            materia=args.materia,
            libro=args.libro,
            solo_formulas=args.solo_formulas,
            incluir_sinapsis=not args.sin_sinapsis,
            incluir_pdf=modo_pdf,
            solo_estudiado=args.solo_estudiado,
        )
        print(json.dumps(hits, ensure_ascii=False, indent=2))

    if args.auditar:
        rep = auditar_boveda(estricto=args.estricto)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        return 0 if rep["ok"] else 1

    if not any([args.normalizar_yaml, args.construir, args.buscar, args.auditar]):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
