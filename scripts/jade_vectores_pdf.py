"""Motor vectorial semántico local (LSA/SVD) e indexador incremental de libros PDF en SQLite para JADE."""

from __future__ import annotations

import contextlib
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

import sys
from jade_config import INDICE_MD, LIBRO_YAML_ORDER, LIBROS_DIR, LIBROS_VAULT_DIR, RAG_SQLITE_DB, WORKSPACE_ROOT
from verificar_formulas import normalizar_math_para_busqueda, normalizar_texto_busqueda
from yaml_utils import dump_frontmatter, escribir_texto_atomico, parse_frontmatter

_STOPWORDS_ES_EN = frozenset(
    {
        "a",
        "al",
        "algo",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "como",
        "con",
        "de",
        "del",
        "el",
        "ella",
        "en",
        "entre",
        "es",
        "esta",
        "este",
        "for",
        "from",
        "in",
        "is",
        "it",
        "la",
        "las",
        "le",
        "lo",
        "los",
        "mas",
        "of",
        "on",
        "or",
        "para",
        "por",
        "que",
        "se",
        "si",
        "sin",
        "sobre",
        "su",
        "sus",
        "that",
        "the",
        "this",
        "to",
        "un",
        "una",
        "uno",
        "with",
        "y",
    }
)

# Puentes de paráfrasis física/intuitiva -> vocabulario técnico canónico en español e inglés
_TESAURO_FISICO: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"\b(?:deslizar|mover|trasladar|correr)\b.*\b(?:linea|recta|accion)\b|\bmisma\s+linea\s+de\s+accion\b"),
        "transmisibilidad deslizable cuerpo rigido operaciones elementales",
    ),
    (
        re.compile(r"\b(?:efecto\s+externo|no\s+altera\s+el\s+equilibrio|equivalencia\s+externa)\b"),
        "transmisibilidad cuerpo rigido sistema equivalente",
    ),
    (
        re.compile(r"\b(?:giro|girar|palanca|brazo|torca|torque)\b"),
        "momento estatico par varignon rotacion couple",
    ),
    (
        re.compile(r"\b(?:rebanadas|acumular|suma\s+continua|area\s+bajo|carga\s+distribuida|repartid[ao])\b"),
        "integral cavalieri cuadratura centroide distributed load",
    ),
    (
        re.compile(r"\b(?:centro\s+de\s+gravedad|equilibrio\s+geometrico|primer\s+momento)\b"),
        "centroide momento estatico varignon centroid first moment area",
    ),
    (
        re.compile(r"\b(?:pendiente|inclinacion|razon\s+de\s+cambio|recta\s+que\s+toca)\b"),
        "derivada tangente subtangente barrow limite",
    ),
    (
        re.compile(r"\b(?:achicar\s+el\s+area|area\s+tiende\s+a\s+cero|intensidad\s+puntual|concentracion\s+en\s+un\s+punto)\b"),
        "limite esfuerzo en un punto promedio cauchy stress point",
    ),
    (
        re.compile(r"\b(?:sin\s+cortante|cortante\s+nulo|cortante\s+cero|esfuerzo\s+maximo|esfuerzo\s+minimo)\b"),
        "esfuerzos principales direcciones principales invariantes",
    ),
]

_LSA_MEM_CACHE: dict[str, Any] | None = None
_PAT_QUERY_PAGE = re.compile(r"\b(?:p[aá]g(?:ina)?\.?|pp?\.)\s*([0-9]+)\b", re.IGNORECASE)


def _raiz_es(tok: str) -> str:
    if len(tok) <= 4:
        return tok
    if tok.endswith("iones") and len(tok) > 6:
        return tok[:-2]
    if tok.endswith("ces") and len(tok) > 5:
        return tok[:-3] + "z"
    if tok.endswith("es") and len(tok) > 5 and tok[-3] in "rlnzd":
        return tok[:-2]
    if tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def expandir_consulta_conceptual(query_norm: str) -> str:
    """Expande paráfrasis cotidianas con términos canónicos para búsquedas conceptuales."""
    extras: list[str] = []
    for pat, expansion in _TESAURO_FISICO:
        if pat.search(query_norm):
            extras.append(expansion)
    return f"{query_norm} {' '.join(extras)}".strip() if extras else query_norm


def _tokenizar_para_lsa(texto_norm: str) -> list[str]:
    palabras = [
        _raiz_es(w)
        for w in re.findall(r"[a-z0-9_]+", texto_norm)
        if w not in _STOPWORDS_ES_EN and len(w) >= 3
    ]
    bigramas = [f"{palabras[i]}__{palabras[i + 1]}" for i in range(len(palabras) - 1)]
    return palabras + bigramas


def construir_modelo_lsa(payload: dict[str, Any]) -> dict[str, Any]:
    """Construye en milisegundos un espacio vectorial semántico LSA (TF-IDF + Truncated SVD) sobre la bóveda."""
    global _LSA_MEM_CACHE
    docs = [
        d
        for d in payload.get("documentos", [])
        if str(d.get("tipo", "")) not in ("moc", "erratas", "indice")
    ]
    firma = (float(payload.get("mtime_max", 0.0)), len(docs))
    if _LSA_MEM_CACHE is not None and _LSA_MEM_CACHE.get("firma") == firma:
        return _LSA_MEM_CACHE

    # Extraer definiciones del glosario para enriquecer notas que usan esos términos
    glosario_map: dict[str, str] = {}
    for d in docs:
        for ent in d.get("glosario_entradas") or []:
            term_n = normalizar_texto_busqueda(str(ent.get("termino", "")))
            sig_n = normalizar_texto_busqueda(str(ent.get("significado", "")))
            if len(term_n) >= 4 and sig_n:
                glosario_map[term_n] = sig_n

    slugs: list[str] = []
    token_lists: list[list[str]] = []
    df_counts: dict[str, int] = {}

    for d in docs:
        slug = d["slug"]
        partes = [
            slug.replace("-", " "),
            " ".join(d.get("aliases") or []),
            str(d.get("materia") or ""),
            " ".join(d.get("palabras_clave") or []),
            str(d.get("extracto") or ""),
            " ".join(sec.get("texto_norm", "") for sec in (d.get("secciones") or [])[:12]),
            " ".join(fm.get("norm", "") for fm in (d.get("formulas") or [])[:20]),
        ]
        base_norm = normalizar_texto_busqueda(" ".join(partes))
        # Inyectar significado del glosario si el término clave aparece en el título/slug
        slug_norm = normalizar_texto_busqueda(slug.replace("-", " "))
        glos_extra = " ".join(sig for term, sig in glosario_map.items() if term in slug_norm)
        full_norm = expandir_consulta_conceptual(f"{base_norm} {glos_extra}".strip())

        toks = _tokenizar_para_lsa(full_norm)
        slugs.append(slug)
        token_lists.append(toks)
        for ut in set(toks):
            df_counts[ut] = df_counts.get(ut, 0) + 1

    n_docs = len(slugs)
    if n_docs == 0:
        modelo_vacio = {"firma": firma, "slugs": [], "vocab": {}, "idf": np.zeros(0), "doc_vecs": np.zeros((0, 0)), "vt": None}
        _LSA_MEM_CACHE = modelo_vacio
        return modelo_vacio

    # Filtrar términos que aportan señal (evitar bigramas huérfanos en corpus grandes, conservar unigramas)
    vocab_terms = sorted(
        t for t, df in df_counts.items() if (df >= 2 or "__" not in t)
    )
    vocab = {t: idx for idx, t in enumerate(vocab_terms)}
    n_vocab = len(vocab)
    if n_vocab == 0:
        modelo_vacio = {"firma": firma, "slugs": slugs, "vocab": {}, "idf": np.zeros(0), "doc_vecs": np.zeros((n_docs, 0)), "vt": None}
        _LSA_MEM_CACHE = modelo_vacio
        return modelo_vacio

    idf = np.array(
        [math.log((1.0 + n_docs) / (1.0 + df_counts[t])) + 1.0 for t in vocab_terms],
        dtype=np.float64,
    )

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for d_idx, toks in enumerate(token_lists):
        tf_local: dict[int, int] = {}
        for t in toks:
            v_idx = vocab.get(t)
            if v_idx is not None:
                tf_local[v_idx] = tf_local.get(v_idx, 0) + 1
        for v_idx, cnt in tf_local.items():
            rows.append(d_idx)
            cols.append(v_idx)
            vals.append((1.0 + math.log(cnt)) * float(idf[v_idx]))

    mat = csr_matrix((vals, (rows, cols)), shape=(n_docs, n_vocab), dtype=np.float64)
    # Normalizar filas TF-IDF antes de SVD para no sesgar hacia archivos largos
    row_norms = np.sqrt(np.asarray(mat.power(2).sum(axis=1)).ravel())
    row_norms[row_norms == 0.0] = 1.0
    mat_norm = mat.multiply(1.0 / row_norms[:, None]).tocsr()

    k_dim = min(28, n_docs - 2, n_vocab - 2)
    vt_proj: np.ndarray | None = None
    if k_dim >= 4:
        try:
            # Vector inicial determinista para reproducibilidad exacta
            v0 = np.ones(min(n_docs, n_vocab), dtype=np.float64)
            u_mat, s_vals, vt_mat = svds(mat_norm, k=k_dim, v0=v0)
            order = np.argsort(-s_vals)
            u_mat = u_mat[:, order]
            s_vals = s_vals[order]
            vt_mat = vt_mat[order, :]
            # Fijar signo determinista en cada componente singular
            for j in range(vt_mat.shape[0]):
                max_i = int(np.argmax(np.abs(vt_mat[j])))
                if vt_mat[j, max_i] < 0:
                    vt_mat[j] *= -1.0
                    u_mat[:, j] *= -1.0
            doc_vecs = u_mat * np.sqrt(np.maximum(s_vals, 1e-9))
            d_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
            d_norms[d_norms == 0.0] = 1.0
            doc_vecs = doc_vecs / d_norms
            vt_proj = vt_mat / np.sqrt(np.maximum(s_vals[:, None], 1e-9))
        except Exception:
            doc_vecs = mat_norm.toarray()
            vt_proj = None
    else:
        doc_vecs = mat_norm.toarray()

    modelo = {
        "firma": firma,
        "slugs": slugs,
        "vocab": vocab,
        "idf": idf,
        "doc_vecs": doc_vecs,
        "vt": vt_proj,
    }
    _LSA_MEM_CACHE = modelo
    return modelo


def consultar_similitud_lsa(query: str, payload: dict[str, Any], top_k: int = 12) -> dict[str, float]:
    """Devuelve {slug: similitud_coseno} en [0, 1] usando el subespacio semántico LSA."""
    modelo = construir_modelo_lsa(payload)
    vocab: dict[str, int] = modelo["vocab"]
    if not vocab or modelo["doc_vecs"].size == 0:
        return {}

    q_norm = expandir_consulta_conceptual(
        f"{normalizar_texto_busqueda(query)} {normalizar_math_para_busqueda(query)}".strip()
    )
    toks = _tokenizar_para_lsa(q_norm)
    if not toks:
        return {}

    q_vec = np.zeros(len(vocab), dtype=np.float64)
    tf_q: dict[int, int] = {}
    for t in toks:
        idx = vocab.get(t)
        if idx is not None:
            tf_q[idx] = tf_q.get(idx, 0) + 1
    if not tf_q:
        return {}

    idf: np.ndarray = modelo["idf"]
    for idx, cnt in tf_q.items():
        q_vec[idx] = (1.0 + math.log(cnt)) * float(idf[idx])

    norm_q = float(np.linalg.norm(q_vec))
    if norm_q <= 0.0:
        return {}
    q_vec /= norm_q

    vt_proj: np.ndarray | None = modelo["vt"]
    if vt_proj is not None:
        q_lat = vt_proj @ q_vec
        n_lat = float(np.linalg.norm(q_lat))
        if n_lat <= 0.0:
            return {}
        q_lat /= n_lat
        sims = modelo["doc_vecs"] @ q_lat
    else:
        sims = modelo["doc_vecs"] @ q_vec

    slugs: list[str] = modelo["slugs"]
    pares = [
        (slugs[i], round(float(sims[i]), 4))
        for i in range(len(slugs))
        if float(sims[i]) >= 0.14
    ]
    pares.sort(key=lambda x: (-x[1], x[0]))
    return dict(pares[:top_k])


def _limpiar_texto_pdf(raw: str) -> str:
    """Une palabras cortadas por guión de cambio de renglón y colapsa espacios ruidosos de OCR."""
    sin_guion = re.sub(r"([A-Za-zÁÉÍÓÚáéíóúñÑ])-\s*\n\s*([a-záéíóúñ])", r"\1\2", raw)
    return re.sub(r"\s+", " ", sin_guion).strip()


_REGLAS_MATERIA_PDF: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"calculo\s+integral|integral\s+calculus"), "Cálculo Integral"),
    (re.compile(r"calculo\s+diferencial|differential\s+calculus|matematicas\s+1"), "Cálculo Diferencial"),
    (re.compile(r"ecuaciones\s+diferenciales|differential\s+equations"), "Ecuaciones Diferenciales"),
    (re.compile(r"algebra\s+lineal|linear\s+algebra"), "Álgebra Lineal"),
    (re.compile(r"geometria\s+analitica|analytic\s+geometry"), "Geometría Analítica"),
    (re.compile(r"\balgebra\b|precalculo|trigonometria"), "Álgebra"),
    (re.compile(r"resistencia\s+de\s+materiales|mechanics\s+of\s+materials|deformable\s+solids"), "Resistencia de Materiales"),
    (re.compile(r"\bestatica\b|\bstatics\b"), "Estática"),
    (re.compile(r"\bdinamica\b|\bdynamics\b"), "Dinámica"),
    (re.compile(r"analisis\s+estructural|structural\s+analysis|tridilosa"), "Análisis Estructural"),
    (re.compile(r"concreto|hormigon|reinforced\s+concrete"), "Diseño en Concreto"),
    (re.compile(r"acero|steel\s+structures"), "Diseño en Acero"),
    (re.compile(r"mecanica\s+de\s+suelos|geotecnia|soil\s+mechanics"), "Mecánica de Suelos"),
]


def _slug_capitalizado(texto: str, max_palabras: int = 5) -> str:
    norm = normalizar_texto_busqueda(texto)
    palabras = [p for p in re.findall(r"[a-z0-9]+", norm) if p not in _STOPWORDS_ES_EN or len(p) >= 4][:max_palabras]
    if not palabras:
        palabras = ["Libro"]
    return "-".join(p.capitalize() for p in palabras)


def _inferir_datos_bibliograficos_pdf(pdf_path: Path, doc_pdf: Any, toc: list[dict[str, Any]]) -> dict[str, Any]:
    """Infiere autor, título, año y materia a partir del nombre del archivo, metadatos y primeras páginas."""
    stem = pdf_path.stem.strip()
    meta_pdf = doc_pdf.metadata or {}

    if " - " in stem:
        parte_tit, parte_aut = stem.split(" - ", 1)
        parte_aut = re.sub(r",\s*vol\.?\s*[0-9]+.*$", "", parte_aut, flags=re.IGNORECASE).strip()
    else:
        parte_tit = str(meta_pdf.get("title") or "").strip() or stem
        parte_aut = str(meta_pdf.get("author") or "").strip() or "Autor por verificar"

    muestra_inicial = "\n".join(
        (doc_pdf[i].get_text("text") or "")[:1200]
        for i in range(min(12, len(doc_pdf)))
    )
    anios_copyright = [
        int(y)
        for y in re.findall(r"(?:copyright|©)[^0-9]{0,25}((?:19|20)[0-9]{2})", muestra_inicial, flags=re.IGNORECASE)
    ]
    if not anios_copyright:
        anios_nombre = [int(y) for y in re.findall(r"\b((?:19|20)[0-9]{2})\b", stem)]
        anios_copyright = anios_nombre
    anio: int | str = max(anios_copyright) if anios_copyright else ""

    toc_titulos = " ".join(str(t.get("titulo") or "") for t in toc[:20])
    universo_norm = normalizar_texto_busqueda(f"{parte_tit} {stem} {toc_titulos}")
    materia = "Ingeniería Estructural"
    for pat_m, nombre_m in _REGLAS_MATERIA_PDF:
        if pat_m.search(universo_norm):
            materia = nombre_m
            break

    # Apellido principal para el slug
    primer_autor = re.split(r",|;| y | and |&", parte_aut)[0].strip()
    palabras_aut = [p for p in re.findall(r"[A-Za-zÁÉÍÓÚáéíóúÑñ]+", primer_autor) if len(p) > 1]
    apellido = normalizar_texto_busqueda(palabras_aut[-1]).capitalize() if palabras_aut else "Autor"
    tit_slug = _slug_capitalizado(parte_tit, max_palabras=4)
    slug = f"{apellido}-{anio}-{tit_slug}" if anio else f"{apellido}-{tit_slug}"

    return {
        "slug": slug,
        "titulo": parte_tit.strip(),
        "autores": parte_aut.strip(),
        "anio": anio,
        "materia": materia,
    }


def auto_ingestar_pdfs_nuevos(
    libros_dir: Path = LIBROS_DIR,
    vault_libros_dir: Path = LIBROS_VAULT_DIR,
    indice_md: Path = INDICE_MD,
    workspace_root: Path = WORKSPACE_ROOT,
) -> list[dict[str, Any]]:
    """Detecta PDFs nuevos en libros/, crea automáticamente su ficha YAML en Obsidian y los enlaza en 00-Indice.md."""
    if not libros_dir.is_dir():
        return []
    vault_libros_dir.mkdir(parents=True, exist_ok=True)

    registrados_abs: set[Path] = set()
    for fp in vault_libros_dir.glob("*.md"):
        meta_f, _ = parse_frontmatter(fp.read_text(encoding="utf-8"))
        rel = str(meta_f.get("archivo_pdf") or "").strip()
        if rel:
            registrados_abs.add((workspace_root / rel).resolve())

    pdfs_nuevos = [
        p for p in sorted(libros_dir.rglob("*.pdf"))
        if p.is_file() and p.resolve() not in registrados_abs
    ]
    if not pdfs_nuevos:
        return []

    ingesta_scripts = WORKSPACE_ROOT / ".agent" / "skills" / "ingestar-libro" / "scripts"
    if str(ingesta_scripts) not in sys.path:
        sys.path.insert(0, str(ingesta_scripts))
    import extraer_indice

    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf  # type: ignore[no-redef]

    creados: list[dict[str, Any]] = []
    for pdf_p in pdfs_nuevos:
        info_idx = extraer_indice.extraer_indice(str(pdf_p))
        with pymupdf.open(pdf_p) as doc_pdf:
            bib = _inferir_datos_bibliograficos_pdf(pdf_p, doc_pdf, info_idx.get("toc") or [])

        offset_est = info_idx.get("offset_pdf_estimado")
        offset_val = int(offset_est) if isinstance(offset_est, int) else 0
        try:
            rel_pdf = str(pdf_p.resolve().relative_to(workspace_root.resolve())).replace("\\", "/")
        except ValueError:
            rel_pdf = f"libros/{pdf_p.name}"

        slug = bib["slug"]
        ficha_dest = vault_libros_dir / f"{slug}.md"
        suf = 2
        while ficha_dest.exists():
            slug = f"{bib['slug']}-{suf}"
            ficha_dest = vault_libros_dir / f"{slug}.md"
            suf += 1

        aliases = [bib["titulo"]]
        if bib["anio"]:
            aliases.append(f"{bib['autores'].split(',')[0].strip()} {bib['anio']}")

        yaml_meta: dict[str, Any] = {
            "tipo": "ficha-libro",
            "materia": bib["materia"],
            "aliases": aliases,
            "autores": bib["autores"],
            "anio": bib["anio"] if bib["anio"] != "" else 0,
            "formato": "pdf",
            "archivo_pdf": rel_pdf,
            "offset_pdf": offset_val,
            "pagina_actual_estudio": 0,
            "ultima_pagina_archivada": 0,
            "estado_fuente": "verificado",
        }
        if not bib["anio"]:
            yaml_meta.pop("anio", None)

        toc_lines: list[str] = []
        for item_t in (info_idx.get("toc") or [])[:35]:
            tit_t = str(item_t.get("titulo") or "").strip()
            pag_t = item_t.get("pagina") or item_t.get("pagina_impresa")
            if tit_t:
                toc_lines.append(f"- {tit_t}" + (f" (PDF p. {pag_t})" if pag_t else ""))
        if not toc_lines:
            toc_lines.append("- *(Índice indexado directamente por texto completo en SQLite `pdf_paginas_fts`)*")

        cuerpo = "\n".join(
            [
                "",
                f"# Ficha Técnica — {bib['titulo']}",
                "",
                f"- **Autores:** {bib['autores']}",
                f"- **Título:** *{bib['titulo']}*",
                f"- **Archivo local:** `{rel_pdf}` ({info_idx['paginas']} páginas PDF · `offset_pdf: {offset_val}`)",
                f"- **Materia principal:** {bib['materia']}",
                "- **Frontera actual con Yeltsin:** `pagina_actual_estudio: 0` *(auto-registrado e indexado por JADE)*.",
                "",
                "---",
                "",
                "## Mapa de contenidos detectado",
                "",
                *toc_lines,
                "",
            ]
        )
        escribir_texto_atomico(ficha_dest, dump_frontmatter(yaml_meta, preferred_order=LIBRO_YAML_ORDER) + cuerpo)

        if indice_md.is_file():
            idx_txt = indice_md.read_text(encoding="utf-8")
            if f"[[{slug}" not in idx_txt:
                linea_nueva = f"- [[{slug}|{bib['autores']} — {bib['titulo']}]] *(PDF local — {bib['materia']})*"
                if "## Libros registrados" in idx_txt:
                    idx_txt = idx_txt.replace("## Libros registrados\n", f"## Libros registrados\n{linea_nueva}\n", 1)
                else:
                    idx_txt = idx_txt.rstrip() + f"\n\n## Libros registrados\n{linea_nueva}\n"
                escribir_texto_atomico(indice_md, idx_txt)

        creados.append(
            {
                "slug": slug,
                "ficha": str(ficha_dest),
                "archivo_pdf": rel_pdf,
                "materia": bib["materia"],
                "offset_pdf": offset_val,
                "paginas_pdf": info_idx["paginas"],
            }
        )

    return creados


def sincronizar_pdfs_sqlite(
    db_path: Path = RAG_SQLITE_DB,
    libros_dir: Path = LIBROS_DIR,
    vault_libros_dir: Path = LIBROS_VAULT_DIR,
    indice_md: Path = INDICE_MD,
    workspace_root: Path = WORKSPACE_ROOT,
) -> dict[str, Any]:
    """Auto-registra PDFs nuevos y sincroniza incrementalmente SQLite FTS5 (cero fricción y cero basura en Obsidian)."""
    nuevos_registrados = auto_ingestar_pdfs_nuevos(
        libros_dir=libros_dir,
        vault_libros_dir=vault_libros_dir,
        indice_md=indice_md,
        workspace_root=workspace_root,
    )
    if not vault_libros_dir.is_dir():
        return {"libros_pdf": 0, "paginas_indexadas": 0, "reindexados": 0, "auto_registrados": []}

    try:
        import pymupdf
    except ImportError:
        import fitz as pymupdf  # type: ignore[no-redef]

    db_path.parent.mkdir(parents=True, exist_ok=True)
    reindexados = 0
    total_paginas = 0
    libros_validos: set[str] = set()

    with contextlib.closing(sqlite3.connect(str(db_path), timeout=8.0)) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pdf_meta (
                libro_slug TEXT PRIMARY KEY,
                materia TEXT,
                archivo_pdf TEXT,
                offset_pdf INTEGER,
                pagina_actual_estudio INTEGER,
                file_mtime_ns INTEGER,
                file_size INTEGER,
                total_paginas INTEGER
            );
            """
        )
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS pdf_paginas_fts USING fts5(
                libro_slug,
                materia,
                pagina_pdf UNINDEXED,
                pagina_impresa UNINDEXED,
                texto_norm,
                snippet_raw UNINDEXED
            );
            """
        )

        prev = {
            row[0]: (row[1], row[2], row[3], row[4])
            for row in conn.execute(
                "SELECT libro_slug, file_mtime_ns, file_size, offset_pdf, total_paginas FROM pdf_meta"
            )
        }

        for ficha_path in sorted(vault_libros_dir.glob("*.md")):
            meta, _ = parse_frontmatter(ficha_path.read_text(encoding="utf-8"))
            if not meta or str(meta.get("formato", "")).lower() != "pdf":
                continue
            rel_pdf = str(meta.get("archivo_pdf") or "").strip()
            if not rel_pdf:
                continue
            pdf_file = (workspace_root / rel_pdf).resolve()
            if not pdf_file.is_file():
                continue

            slug = ficha_path.stem
            libros_validos.add(slug)
            materia = str(meta.get("materia") or "General")
            offset = int(meta.get("offset_pdf") or 0)
            pag_estudio = int(meta.get("pagina_actual_estudio") if meta.get("pagina_actual_estudio") is not None else (meta.get("ultima_pagina_archivada") or 0))
            st = pdf_file.stat()

            if slug in prev and prev[slug][:3] == (st.st_mtime_ns, st.st_size, offset):
                total_paginas += int(prev[slug][3] or 0)
                conn.execute(
                    "UPDATE pdf_meta SET materia = ?, pagina_actual_estudio = ? WHERE libro_slug = ?",
                    (materia, pag_estudio, slug),
                )
                continue

            conn.execute("DELETE FROM pdf_paginas_fts WHERE libro_slug = ?", (slug,))
            rows_insert: list[tuple[str, str, int, int, str, str]] = []
            with pymupdf.open(pdf_file) as doc_pdf:
                n_pags = len(doc_pdf)
                for idx_p in range(n_pags):
                    raw_txt = doc_pdf[idx_p].get_text("text") or ""
                    clean_txt = _limpiar_texto_pdf(raw_txt)
                    if len(clean_txt) < 15:
                        continue
                    pag_pdf = idx_p + 1
                    pag_imp = pag_pdf - offset
                    norm_txt = normalizar_texto_busqueda(clean_txt)
                    rows_insert.append(
                        (
                            slug,
                            materia,
                            pag_pdf,
                            pag_imp,
                            norm_txt,
                            clean_txt[:300],
                        )
                    )

            if rows_insert:
                conn.executemany(
                    "INSERT INTO pdf_paginas_fts (libro_slug, materia, pagina_pdf, pagina_impresa, texto_norm, snippet_raw) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows_insert,
                )
            conn.execute(
                "INSERT OR REPLACE INTO pdf_meta "
                "(libro_slug, materia, archivo_pdf, offset_pdf, pagina_actual_estudio, file_mtime_ns, file_size, total_paginas) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (slug, materia, rel_pdf, offset, pag_estudio, st.st_mtime_ns, st.st_size, len(rows_insert)),
            )
            total_paginas += len(rows_insert)
            reindexados += 1

        for old_slug in set(prev) - libros_validos:
            conn.execute("DELETE FROM pdf_meta WHERE libro_slug = ?", (old_slug,))
            conn.execute("DELETE FROM pdf_paginas_fts WHERE libro_slug = ?", (old_slug,))
        conn.commit()

    return {
        "libros_pdf": len(libros_validos),
        "paginas_indexadas": total_paginas,
        "reindexados": reindexados,
        "auto_registrados": nuevos_registrados,
    }


def buscar_en_pdfs_sqlite(
    query: str,
    limite: int = 4,
    materia: str | None = None,
    libro: str | None = None,
    solo_estudiado: bool = False,
    db_path: Path = RAG_SQLITE_DB,
) -> list[dict[str, Any]]:
    """Busca páginas exactas en los libros PDF indexados respetando y etiquetando la frontera de estudio."""
    sincronizar_pdfs_sqlite(db_path=db_path)
    if not db_path.is_file():
        return []

    target_pages = sorted({int(m.group(1)) for m in _PAT_QUERY_PAGE.finditer(query)})
    q_sin_pag = _PAT_QUERY_PAGE.sub(" ", query)
    q_exp = expandir_consulta_conceptual(normalizar_texto_busqueda(q_sin_pag))
    tokens = [
        t
        for t in dict.fromkeys(re.findall(r"[a-z0-9_]+", q_exp))
        if t not in _STOPWORDS_ES_EN and len(t) >= 3
    ]

    filtro_mat = normalizar_texto_busqueda(materia) if materia else None
    filtro_lib = normalizar_texto_busqueda(libro) if libro else None

    resultados: list[dict[str, Any]] = []
    with contextlib.closing(sqlite3.connect(str(db_path), timeout=4.0)) as conn:
        meta_libros = {
            row[0]: {
                "materia": row[1],
                "archivo_pdf": row[2],
                "offset_pdf": int(row[3] or 0),
                "pagina_actual_estudio": int(row[4] or 0),
            }
            for row in conn.execute(
                "SELECT libro_slug, materia, archivo_pdf, offset_pdf, pagina_actual_estudio FROM pdf_meta"
            )
        }
        if not meta_libros:
            return []

        rows_raw: list[tuple[str, str, int, int, str, float]] = []
        if target_pages and not tokens:
            placeholders = ",".join("?" for _ in target_pages)
            cur = conn.execute(
                f"SELECT libro_slug, materia, pagina_pdf, pagina_impresa, snippet_raw, -10.0 "
                f"FROM pdf_paginas_fts WHERE pagina_impresa IN ({placeholders}) LIMIT ?",
                (*target_pages, limite * 4),
            )
            rows_raw = [(r[0], r[1], int(r[2]), int(r[3]), str(r[4]), float(r[5])) for r in cur]
        elif tokens:
            fts_expr = " OR ".join(f'"{t}"*' for t in tokens[:8])
            cur = conn.execute(
                """
                SELECT libro_slug, materia, pagina_pdf, pagina_impresa, snippet_raw, bm25(pdf_paginas_fts) AS rank
                FROM pdf_paginas_fts
                WHERE pdf_paginas_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_expr, max(16, limite * 5)),
            )
            rows_raw = [(r[0], r[1], int(r[2]), int(r[3]), str(r[4]), float(r[5])) for r in cur]

        for lib_slug, mat, pag_pdf, pag_imp, snip, bm25_val in rows_raw:
            if filtro_mat and filtro_mat not in normalizar_texto_busqueda(mat):
                continue
            if filtro_lib and filtro_lib not in normalizar_texto_busqueda(lib_slug.replace("-", " ")):
                continue

            info_l = meta_libros.get(lib_slug, {})
            pag_est = int(info_l.get("pagina_actual_estudio", 0))
            estudiado = pag_imp > 0 and pag_est > 0 and pag_imp <= pag_est
            if solo_estudiado and not estudiado:
                continue

            est_ep = "estudiado_en_pdf" if estudiado else "biblioteca_no_cursada"
            base_sc = min(14.0, max(2.5, abs(bm25_val) * 1.6))
            if target_pages and pag_imp in target_pages:
                base_sc += 10.0
            score = round(base_sc, 2)
            etiqueta_pag = f"p. {pag_imp} (PDF p. {pag_pdf})" if pag_imp > 0 else f"PDF p. {pag_pdf}"

            resultados.append(
                {
                    "slug": lib_slug,
                    "ruta": str(info_l.get("archivo_pdf") or ""),
                    "tipo": "pagina-pdf",
                    "materia": mat,
                    "capitulo_pagina": etiqueta_pag,
                    "dominio_usuario": 3 if estudiado else 0,
                    "estado_epistemico": est_ep,
                    "cita_trazable": f"[Biblioteca PDF · {lib_slug} · {etiqueta_pag} · {est_ep}]",
                    "score": score,
                    "coincidencias_titulo": [{"linea": pag_pdf, "texto": f"{lib_slug} — {etiqueta_pag}"}],
                    "secciones_relevantes": [
                        {
                            "titulo": etiqueta_pag,
                            "linea_inicio": pag_pdf,
                            "linea_fin": pag_pdf,
                            "pagina": [pag_imp] if pag_imp > 0 else [],
                            "snippet": snip[:240],
                        }
                    ],
                    "formulas_coincidentes": [],
                    "extracto": snip[:240],
                }
            )

    resultados.sort(key=lambda x: (-x["score"], x["slug"], x["secciones_relevantes"][0]["linea_inicio"]))
    return resultados[:limite]
