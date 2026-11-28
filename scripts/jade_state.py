"""Motor transaccional de memoria pedagógica (SM-2), prerrequisitos y sincronización con Obsidian."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from typing import Any

from jade_config import (
    CONCEPTOS_DIR,
    ESTADO_JSON,
    FORMULAS_DIR,
    KNOWLEDGE_YAML_ORDER,
    LIBRO_YAML_ORDER,
    LIBROS_VAULT_DIR,
    PERFIL_MD,
    PROCEDIMIENTOS_DIR,
    STATE_LOCK_FILE,
    VAULT_ROOT,
    asegurar_utf8_stdio,
)
from jade_presencia import actualizar_presencia_segura
from yaml_utils import bloqueo_archivo, escribir_texto_atomico, parse_frontmatter, update_markdown_frontmatter


def _hoy(fecha_str: str | None = None) -> dt.date:
    if fecha_str:
        return dt.date.fromisoformat(fecha_str)
    return dt.date.today()


def _limpiar_wikilink(ref: str) -> str:
    m = re.search(r"\[\[([^\]|#]+)", ref)
    return m.group(1).strip() if m else ref.strip()


def _descubrir_notas_estudio() -> dict[str, Path]:
    notas: dict[str, Path] = {}
    for folder in (CONCEPTOS_DIR, FORMULAS_DIR, PROCEDIMIENTOS_DIR):
        if folder.exists():
            for p in sorted(folder.rglob("*.md")):
                notas[p.stem] = p
    return notas


def cargar_estado(ruta: Path = ESTADO_JSON) -> dict[str, Any]:
    """Carga el registro JSON de dominio; inicializa estructura base si no existe."""
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    return {
        "version": 1,
        "alumno": "Yeltsin",
        "ultima_actualizacion": _hoy().isoformat(),
        "temas": {},
        "evaluacion_diagnostica": {
            "zill_precalculo_completada": False,
            "resultados": {},
        },
        "historial_evaluaciones": [],
    }


def guardar_estado(estado: dict[str, Any], ruta: Path = ESTADO_JSON) -> None:
    """Persiste estado_estudio.json de forma atómica con codificación UTF-8."""
    estado["ultima_actualizacion"] = _hoy().isoformat()
    escribir_texto_atomico(ruta, json.dumps(estado, ensure_ascii=False, indent=2) + "\n")


def sincronizar_desde_boveda(estado: dict[str, Any]) -> dict[str, Any]:
    """Incorpora notas de Conceptos/, Formulas/ y Procedimientos/ sin perder progreso SM-2."""
    notas = _descubrir_notas_estudio()
    temas = estado.setdefault("temas", {})

    for slug, path in notas.items():
        meta, _ = parse_frontmatter(path.read_text(encoding="utf-8"))
        prereqs = [_limpiar_wikilink(x) for x in (meta.get("prerrequisitos") or [])]
        estado_fuente = meta.get("estado_fuente") or meta.get("estado") or "verificado"
        ruta_rel = str(path.relative_to(VAULT_ROOT)).replace("\\", "/")
        if slug not in temas:
            temas[slug] = {
                "ruta_rel": ruta_rel,
                "materia": meta.get("materia") or "Sin clasificar",
                "capitulo_pagina": meta.get("capitulo_pagina") or "",
                "estado_fuente": estado_fuente,
                "prerrequisitos": prereqs,
                "nivel_dominio": 0,
                "easiness": 2.5,
                "repeticiones": 0,
                "intervalo_dias": 0,
                "ultimo_repaso": None,
                "proximo_repaso": None,
                "aciertos": 0,
                "errores": 0,
                "errores_recientes": [],
            }
        else:
            temas[slug]["ruta_rel"] = ruta_rel
            temas[slug]["materia"] = meta.get("materia") or temas[slug]["materia"]
            temas[slug]["capitulo_pagina"] = meta.get("capitulo_pagina") or temas[slug].get("capitulo_pagina", "")
            temas[slug]["estado_fuente"] = estado_fuente
            temas[slug]["prerrequisitos"] = prereqs
    return estado


def calcular_retencion_fsrs(item: dict[str, Any], fecha: dt.date | None = None) -> float:
    """Calcula la probabilidad de recuerdo hoy R(t) en [0, 1] con la curva de olvido FSRS v5."""
    hoy = fecha or _hoy()
    ult_str = item.get("ultimo_repaso")
    if not ult_str or int(item.get("nivel_dominio", 0)) <= 0:
        return 0.0
    try:
        ult = dt.date.fromisoformat(str(ult_str))
    except ValueError:
        return 0.0
    delta_t = max(0.0, float((hoy - ult).days))
    estabilidad = float(item.get("estabilidad_fsrs") or max(1.0, float(item.get("intervalo_dias") or 1.0)))
    # FSRS v4.5/v5 power-law forgetting curve: R(t=S) = 0.90
    ret = (1.0 + (19.0 / 81.0) * (delta_t / max(0.25, estabilidad))) ** (-0.5)
    return round(max(0.0, min(1.0, ret)), 4)


def aplicar_sm2(item: dict[str, Any], calidad: int, fecha: dt.date) -> dict[str, Any]:
    """Aplica el algoritmo híbrido SM-2 + FSRS DSR (calidad 0..5) y actualiza dominio, estabilidad y fechas."""
    if not 0 <= calidad <= 5:
        raise ValueError(f"La calidad SM-2 debe estar en 0..5 (recibido: {calidad})")

    ef = float(item.get("easiness", 2.5))
    reps = int(item.get("repeticiones", 0))
    prev_ivl = int(item.get("intervalo_dias", 0))
    nivel = int(item.get("nivel_dominio", 0))
    dif_fsrs = float(item.get("dificultad_fsrs", 5.0))
    est_prev = float(item.get("estabilidad_fsrs", max(1.0, float(prev_ivl or 1))))
    ret_prev = calcular_retencion_fsrs(item, fecha) if item.get("ultimo_repaso") else 0.9

    if calidad < 3:
        reps = 0
        ivl = 1
        nivel = max(1, nivel - 1) if nivel > 0 else 1
        item["errores"] = int(item.get("errores", 0)) + 1
        dif_fsrs = min(10.0, round(dif_fsrs + 0.8 * (3 - calidad), 3))
        est_nueva = round(max(1.0, est_prev * 0.45), 3)
    else:
        if reps == 0:
            ivl = 1
        elif reps == 1:
            ivl = 6
        else:
            ivl = max(1, round(prev_ivl * ef))
        reps += 1
        delta_nivel = 1 if calidad >= 4 else 0
        nivel = min(5, max(1, nivel + delta_nivel if nivel > 0 else (3 if calidad >= 4 else 2)))
        item["aciertos"] = int(item.get("aciertos", 0)) + 1
        dif_fsrs = max(1.0, min(10.0, round(dif_fsrs - 0.35 * (calidad - 3.5), 3)))
        ganancia_fsrs = 1.0 + (0.45 + 0.25 * (calidad - 3)) * (1.15 - 0.06 * dif_fsrs) * (1.0 + 0.5 * (1.0 - ret_prev))
        est_nueva = round(max(float(ivl), est_prev * max(1.15, ganancia_fsrs)), 3)

    ef = max(1.3, round(ef + (0.1 - (5 - calidad) * (0.08 + (5 - calidad) * 0.02)), 3))
    item["easiness"] = ef
    item["repeticiones"] = reps
    item["intervalo_dias"] = ivl
    item["nivel_dominio"] = nivel
    item["dificultad_fsrs"] = dif_fsrs
    item["estabilidad_fsrs"] = est_nueva
    item["ultimo_repaso"] = fecha.isoformat()
    item["proximo_repaso"] = (fecha + dt.timedelta(days=ivl)).isoformat()
    return item


def propagar_credito_implicito_dag(
    estado: dict[str, Any],
    slug: str,
    calidad: int,
    fecha: dt.date,
) -> dict[str, list[dict[str, Any]]]:
    """Propaga crédito fraccional FIRe hacia los prerrequisitos en el DAG tras una evaluación."""
    temas = estado.get("temas", {})
    if slug not in temas:
        return {"acreditados": [], "reforzar": []}

    visitados: set[str] = {slug}
    cola: list[tuple[str, int]] = [(pre, 1) for pre in temas[slug].get("prerrequisitos", [])]
    acreditados: list[dict[str, Any]] = []
    reforzar: list[dict[str, Any]] = []

    while cola:
        nodo, dist = cola.pop(0)
        if nodo in visitados or nodo not in temas:
            continue
        visitados.add(nodo)
        info_pre = temas[nodo]

        if dist < 3:
            for sub_pre in info_pre.get("prerrequisitos", []):
                if sub_pre not in visitados:
                    cola.append((sub_pre, dist + 1))

        peso = round(0.5**dist, 3)
        niv_pre = int(info_pre.get("nivel_dominio", 0))
        if calidad >= 4 and niv_pre > 0:
            cred_prev = float(info_pre.get("creditos_implicitos", 0.0))
            info_pre["creditos_implicitos"] = round(cred_prev + peso, 3)
            est_prev = float(info_pre.get("estabilidad_fsrs") or max(1.0, float(info_pre.get("intervalo_dias") or 1)))
            est_nueva = round(est_prev * (1.0 + 0.30 * peso), 3)
            info_pre["estabilidad_fsrs"] = est_nueva

            # Si el prerrequisito estaba vencido o por vencer pronto, extender su próximo repaso proporcionalmente
            prox_str = info_pre.get("proximo_repaso")
            ivl_pre = max(1, int(info_pre.get("intervalo_dias") or 1))
            dias_bonus = max(1, round(ivl_pre * 0.5 * peso))
            base_date = fecha
            if prox_str:
                try:
                    p_date = dt.date.fromisoformat(str(prox_str))
                    if p_date > fecha:
                        base_date = p_date
                except ValueError:
                    pass
            nuevo_prox = (base_date + dt.timedelta(days=dias_bonus)).isoformat()
            info_pre["proximo_repaso"] = nuevo_prox
            acreditados.append(
                {
                    "slug": nodo,
                    "distancia": dist,
                    "credito": peso,
                    "nuevo_proximo_repaso": nuevo_prox,
                }
            )
        elif calidad < 3:
            ret_pre = calcular_retencion_fsrs(info_pre, fecha)
            if niv_pre < 3 or (niv_pre > 0 and ret_pre < 0.85):
                reforzar.append(
                    {
                        "slug": nodo,
                        "distancia": dist,
                        "nivel_dominio": niv_pre,
                        "retencion_estimada": ret_pre,
                    }
                )

    return {"acreditados": acreditados, "reforzar": reforzar}


def registrar_evaluacion(
    estado: dict[str, Any],
    slug: str,
    calidad: int,
    fecha: dt.date | None = None,
    error_tipo: str | None = None,
    error_detalle: str | None = None,
    propagar_grafo: bool = True,
) -> dict[str, Any]:
    """Registra una evaluación sobre un nodo del grafo, propaga crédito implícito FIRe y actualiza historial."""
    hoy = fecha or _hoy()
    sincronizar_desde_boveda(estado)
    temas = estado["temas"]
    if slug not in temas:
        raise KeyError(f"Tema '{slug}' no existe en la bóveda.")

    item = aplicar_sm2(temas[slug], calidad, hoy)
    if error_tipo or error_detalle:
        errores_rec = item.setdefault("errores_recientes", [])
        errores_rec.append(
            {
                "fecha": hoy.isoformat(),
                "tipo": error_tipo or "CONCEPTUAL",
                "detalle": error_detalle or "",
            }
        )
        item["errores_recientes"] = errores_rec[-5:]

    propagacion = (
        propagar_credito_implicito_dag(estado, slug, calidad, hoy)
        if propagar_grafo
        else {"acreditados": [], "reforzar": []}
    )

    estado.setdefault("historial_evaluaciones", []).append(
        {
            "fecha": hoy.isoformat(),
            "slug": slug,
            "calidad": calidad,
            "nivel_resultante": item["nivel_dominio"],
            "proximo_repaso": item["proximo_repaso"],
            "error_tipo": error_tipo,
            "credito_implicito": [a["slug"] for a in propagacion["acreditados"]],
        }
    )
    item["credito_implicito_propagado"] = propagacion["acreditados"]
    if propagacion["reforzar"]:
        item["prerrequisitos_a_reforzar"] = propagacion["reforzar"]
    return item


def verificar_prerrequisitos(
    estado: dict[str, Any],
    slug: str,
    umbral: int = 3,
    recursivo: bool = True,
) -> dict[str, Any]:
    """Comprueba si todos los prerrequisitos (directos y en cascada) cumplen el dominio mínimo."""
    temas = estado.get("temas", {})
    if slug not in temas:
        raise KeyError(f"Tema '{slug}' no existe.")

    orden_topologico: list[str] = []
    profundidad: dict[str, int] = {}
    visitados: set[str] = {slug}

    def _visitar(nodo: str, nivel_prof: int) -> None:
        info_n = temas.get(nodo) or {}
        for pre in info_n.get("prerrequisitos", []):
            if pre in visitados:
                continue
            visitados.add(pre)
            profundidad[pre] = nivel_prof
            if recursivo and pre in temas:
                _visitar(pre, nivel_prof + 1)
            orden_topologico.append(pre)

    _visitar(slug, 1)

    faltantes: list[dict[str, Any]] = []
    for pre in orden_topologico:
        info = temas.get(pre)
        nivel = info.get("nivel_dominio", 0) if info else 0
        if nivel < umbral:
            faltantes.append(
                {
                    "slug": pre,
                    "nivel_actual": nivel,
                    "requerido": umbral,
                    "distancia": profundidad.get(pre, 1),
                }
            )

    return {
        "tema": slug,
        "listo": len(faltantes) == 0,
        "prerrequisitos_pendientes": faltantes,
        "cadena_completa": orden_topologico,
        "orden_estudio_sugerido": [f["slug"] for f in faltantes] + [slug] if faltantes else [slug],
    }


def obtener_pendientes_repaso(estado: dict[str, Any], fecha: dt.date | None = None) -> list[dict[str, Any]]:
    """Devuelve temas cuyo `proximo_repaso` está vencido o vence hoy, con retención FSRS estimada."""
    hoy_dt = fecha or _hoy()
    hoy = hoy_dt.isoformat()
    pendientes = []
    for slug, info in estado.get("temas", {}).items():
        prox = info.get("proximo_repaso")
        if prox and prox <= hoy:
            pendientes.append(
                {
                    "slug": slug,
                    "materia": info.get("materia"),
                    "nivel_dominio": info.get("nivel_dominio", 0),
                    "retencion_estimada": calcular_retencion_fsrs(info, hoy_dt),
                    "ultimo_repaso": info.get("ultimo_repaso"),
                    "proximo_repaso": prox,
                    "errores_recientes": info.get("errores_recientes", []),
                }
            )
    pendientes.sort(key=lambda x: (x["proximo_repaso"], x["nivel_dominio"], x["retencion_estimada"], x["slug"]))
    return pendientes


def _resumen_avance_libros() -> list[dict[str, Any]]:
    """Lee el YAML estructurado de las fichas de libros distinguiendo página estudiada vs página archivada."""
    libros: list[dict[str, Any]] = []
    if not LIBROS_VAULT_DIR.exists():
        return libros
    for p in sorted(LIBROS_VAULT_DIR.glob("*.md")):
        meta, _ = parse_frontmatter(p.read_text(encoding="utf-8"))
        if not meta:
            continue
        ult = meta.get("ultima_pagina_archivada")
        ult_int = int(ult) if isinstance(ult, int) else 0
        est_raw = meta.get("pagina_actual_estudio")
        est_int = int(est_raw) if isinstance(est_raw, int) else 0
        libros.append(
            {
                "slug": p.stem,
                "materia": meta.get("materia") or "",
                "formato": meta.get("formato") or "",
                "pagina_actual_estudio": est_int,
                "siguiente_pagina_estudio": est_int + 1,
                "ultima_pagina_archivada": ult,
                "siguiente_pagina": (ult_int + 1) if isinstance(ult, int) else None,
                "colchon_paginas_ingestadas": max(0, ult_int - est_int),
                "offset_pdf": meta.get("offset_pdf"),
                "archivo_pdf": meta.get("archivo_pdf"),
            }
        )
    return libros


def avanzar_libro(
    libro_query: str,
    pagina_estudio: int | None = None,
    ultima_archivada: int | None = None,
    estado: dict[str, Any] | None = None,
    fecha: dt.date | None = None,
) -> dict[str, Any]:
    """Actualiza la frontera co-evolutiva ('Aprender Conmigo') de un libro en su ficha YAML y estado."""
    if not LIBROS_VAULT_DIR.is_dir():
        raise FileNotFoundError(f"No existe carpeta de libros: {LIBROS_VAULT_DIR}")

    q_low = libro_query.strip().lower()
    candidato: Path | None = None
    for fp in sorted(LIBROS_VAULT_DIR.glob("*.md")):
        txt_f = fp.read_text(encoding="utf-8")
        meta_f, _ = parse_frontmatter(txt_f)
        aliases = " ".join(str(a) for a in (meta_f.get("aliases") or []))
        universo = f"{fp.stem} {aliases} {meta_f.get('autores', '')} {meta_f.get('materia', '')}".lower()
        if fp.stem.lower() == q_low:
            candidato = fp
            break
        if q_low in universo and candidato is None:
            candidato = fp

    if candidato is None:
        raise KeyError(f"No se encontró ficha de libro que coincida con '{libro_query}'.")

    original = candidato.read_text(encoding="utf-8")
    meta, _ = parse_frontmatter(original)
    prev_est = int(meta.get("pagina_actual_estudio") or 0)
    prev_arch = int(meta.get("ultima_pagina_archivada") or 0)

    nuevo_est = int(pagina_estudio) if pagina_estudio is not None else prev_est
    nuevo_arch = int(ultima_archivada) if ultima_archivada is not None else prev_arch
    if str(meta.get("formato", "")).lower() == "fisico" and nuevo_arch < nuevo_est:
        nuevo_arch = nuevo_est

    actualizado = update_markdown_frontmatter(
        original,
        {
            "pagina_actual_estudio": max(0, nuevo_est),
            "ultima_pagina_archivada": max(0, nuevo_arch),
        },
        preferred_order=LIBRO_YAML_ORDER,
    )
    if actualizado != original:
        escribir_texto_atomico(candidato, actualizado)

    hoy = fecha or _hoy()
    if estado is not None:
        hist_lib = estado.setdefault("historial_avance_libros", [])
        hist_lib.append(
            {
                "fecha": hoy.isoformat(),
                "libro": candidato.stem,
                "pagina_anterior": prev_est,
                "pagina_actual_estudio": max(0, nuevo_est),
                "ultima_pagina_archivada": max(0, nuevo_arch),
            }
        )
        estado["historial_avance_libros"] = hist_lib[-40:]

    try:
        import jade_vectores_pdf

        jade_vectores_pdf.sincronizar_pdfs_sqlite()
    except Exception:
        pass

    return {
        "libro": candidato.stem,
        "materia": meta.get("materia") or "",
        "formato": meta.get("formato") or "",
        "pagina_anterior_estudio": prev_est,
        "pagina_actual_estudio": max(0, nuevo_est),
        "siguiente_pagina_estudio": max(0, nuevo_est) + 1,
        "ultima_pagina_archivada": max(0, nuevo_arch),
        "colchon_paginas_ingestadas": max(0, max(0, nuevo_arch) - max(0, nuevo_est)),
    }


def generar_plan_hoy(estado: dict[str, Any], fecha: dt.date | None = None, umbral: int = 3) -> dict[str, Any]:
    """Genera el plan diario priorizado: repasos SM-2, errores a re-preguntar, temas desbloqueados y libros."""
    hoy = fecha or _hoy()
    pendientes = obtener_pendientes_repaso(estado, fecha=hoy)

    # Priorizar repasos: menor nivel de dominio, menor retención FSRS y fecha más vencida
    repasos_urgentes = sorted(
        pendientes,
        key=lambda x: (x["nivel_dominio"], x.get("retencion_estimada", 1.0), x["proximo_repaso"], x["slug"]),
    )

    fallos_repreguntar: list[dict[str, Any]] = []
    desbloqueados: list[dict[str, Any]] = []
    bloqueados: list[dict[str, Any]] = []

    for slug, info in sorted(estado.get("temas", {}).items()):
        for err in info.get("errores_recientes", [])[-2:]:
            fallos_repreguntar.append(
                {
                    "slug": slug,
                    "materia": info.get("materia"),
                    "fecha": err.get("fecha"),
                    "tipo": err.get("tipo"),
                    "detalle": err.get("detalle"),
                }
            )
        if int(info.get("nivel_dominio", 0)) == 0:
            chk = verificar_prerrequisitos(estado, slug, umbral=umbral, recursivo=True)
            item_tema = {
                "slug": slug,
                "materia": info.get("materia"),
                "capitulo_pagina": info.get("capitulo_pagina") or "",
            }
            if chk["listo"]:
                desbloqueados.append(item_tema)
            else:
                bloqueados.append(
                    {
                        **item_tema,
                        "primer_prerrequisito_faltante": chk["prerrequisitos_pendientes"][0]["slug"],
                        "orden_estudio_sugerido": chk["orden_estudio_sugerido"],
                    }
                )

    libros = _resumen_avance_libros()
    puentes_sinapticos: list[dict[str, Any]] = []
    try:
        import jade_sinapsis

        red = jade_sinapsis.construir_red_sinaptica(estado=estado)
        puentes_sinapticos = [
            p
            for p in (red["puentes_explicitos"] + red["puentes_latentes"])
            if p["estado"] in ("activa", "en_formacion")
        ][:4]
    except Exception:
        puentes_sinapticos = []

    partes_resumen: list[str] = []
    if repasos_urgentes:
        top_r = repasos_urgentes[0]
        partes_resumen.append(
            f"{len(repasos_urgentes)} repasos SM-2 vencidos (prioridad: {top_r['slug']}, nivel {top_r['nivel_dominio']}/5)"
        )
    if fallos_repreguntar:
        partes_resumen.append(f"{len(fallos_repreguntar)} error(es) reciente(s) por re-preguntar")
    if desbloqueados:
        partes_resumen.append(f"{len(desbloqueados)} tema(s) nuevo(s) desbloqueado(s): {', '.join(d['slug'] for d in desbloqueados[:2])}")
    elif bloqueados:
        partes_resumen.append(
            f"siguiente ruta bloqueada por {bloqueados[0]['primer_prerrequisito_faltante']}"
        )

    return {
        "fecha": hoy.isoformat(),
        "total_repasos_vencidos": len(repasos_urgentes),
        "repasos_urgentes": repasos_urgentes[:5],
        "fallos_a_repreguntar": fallos_repreguntar[:5],
        "temas_desbloqueados": desbloqueados[:5],
        "temas_bloqueados": bloqueados[:5],
        "puentes_sinapticos_sugeridos": puentes_sinapticos,
        "avance_libros": libros,
        "resumen_sugerido": " · ".join(partes_resumen) or "Todo al día: puedes avanzar en cualquiera de tus libros.",
    }


def _extraer_seccion_manual(texto_perfil: str, encabezado: str, reemplazo_defecto: list[str]) -> list[str]:
    m = re.search(rf"^## {re.escape(encabezado)}\s*\n(.*?)(?=^## |\Z)", texto_perfil, flags=re.M | re.S)
    if not m:
        return reemplazo_defecto
    lines = [ln.rstrip() for ln in m.group(1).strip().splitlines() if ln.strip()]
    return lines if lines else reemplazo_defecto


def sincronizar_obsidian(estado: dict[str, Any], fecha: dt.date | None = None) -> None:
    """Actualiza Perfil-Yeltsin.md con tabla SM-2 real y sincroniza frontmatter en Conceptos/Formulas."""
    hoy = fecha or _hoy()
    notas = _descubrir_notas_estudio()
    temas = estado.get("temas", {})

    # 1. Actualizar propiedades de estudio en el YAML de cada nota
    for slug, path in notas.items():
        if slug not in temas:
            continue
        info = temas[slug]
        original = path.read_text(encoding="utf-8")
        actualizado = update_markdown_frontmatter(
            original,
            {
                "estado_fuente": info.get("estado_fuente", "verificado"),
                "dominio_usuario": info.get("nivel_dominio", 0),
                "proximo_repaso": info.get("proximo_repaso"),
            },
            preferred_order=KNOWLEDGE_YAML_ORDER,
        )
        if actualizado != original:
            escribir_texto_atomico(path, actualizado)

    # 2. Regenerar Usuario/Perfil-Yeltsin.md preservando notas cualitativas existentes
    perfil_prev = PERFIL_MD.read_text(encoding="utf-8") if PERFIL_MD.exists() else ""
    pendientes = obtener_pendientes_repaso(estado, hoy)

    rows = [
        "| Tema | Materia | Nivel (0–5) | Último repaso | Próximo repaso | Estado |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for slug in sorted(temas.keys()):
        t = temas[slug]
        niv = t.get("nivel_dominio", 0)
        ult = t.get("ultimo_repaso") or "—"
        prox = t.get("proximo_repaso") or "—"
        if niv == 0:
            est = "Sin estudiar"
        elif prox != "—" and prox <= hoy.isoformat():
            est = "Repaso vencido"
        elif niv >= 4:
            est = "Consolidado"
        else:
            est = "En progreso"
        rows.append(f"| [[{slug}]] | {t.get('materia', '')} | {niv}/5 | {ult} | {prox} | {est} |")

    vencidos_lines = [
        f"- [[{p['slug']}]] (Nivel {p['nivel_dominio']}/5 · vencido: {p['proximo_repaso']})"
        for p in pendientes
    ] or ["- Sin repasos vencidos al día de hoy."]

    domina_lines = _extraer_seccion_manual(
        perfil_prev,
        "Qué domina",
        ["- *(Se actualiza al confirmar aciertos en `jade_state.py`)*"],
    )
    huecos_lines = _extraer_seccion_manual(
        perfil_prev,
        "Qué le cuesta / Huecos detectados",
        ["- *(Sin huecos registrados)*"],
    )

    errores_globales: list[str] = []
    for slug, t in sorted(temas.items()):
        for err in t.get("errores_recientes", [])[-2:]:
            errores_globales.append(
                f"- [[{slug}]] ({err['fecha']} · `{err['tipo']}`): {err['detalle']}"
            )
    if not errores_globales:
        errores_globales = _extraer_seccion_manual(
            perfil_prev,
            "Fallos recientes (para re-preguntar)",
            ["- *(Sin fallos pendientes)*"],
        )

    aciertos_lines = _extraer_seccion_manual(
        perfil_prev,
        "Aciertos confirmados",
        ["- *(Sin evaluaciones registradas aún)*"],
    )

    diag = estado.get("evaluacion_diagnostica", {})
    diag_estado = "Completada" if diag.get("zill_precalculo_completada") else "Pendiente (56 reactivos en Zill PDF pp. 16–19)"

    libros_rows = [
        "| Libro | Materia | Formato | Pág. estudiada juntos | Última pág. archivada | Siguiente pág. estudio |",
        "| :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for lb in _resumen_avance_libros():
        ult_str = str(lb["ultima_pagina_archivada"]) if lb["ultima_pagina_archivada"] is not None else "PDF completo"
        libros_rows.append(
            f"| [[{lb['slug']}]] | {lb['materia']} | {lb['formato']} | "
            f"p. {lb['pagina_actual_estudio']} | {ult_str} | p. {lb['siguiente_pagina_estudio']} |"
        )

    nuevo_perfil = "\n".join(
        [
            "---",
            "tipo: perfil-usuario",
            "alumno: Yeltsin",
            f"ultima_actualizacion: {hoy.isoformat()}",
            "---",
            "",
            "# Memoria del Usuario — Yeltsin",
            "",
            f"- **Última actualización:** {hoy.isoformat()}",
            f"- **Evaluación diagnóstica (Zill Precálculo):** {diag_estado}",
            "- **Fuente de estado SM-2:** `Usuario/estado_estudio.json`",
            "",
            "## Frontera de lectura por libro",
            *libros_rows,
            "",
            "## Repasos vencidos hoy",
            *vencidos_lines,
            "",
            "## Tabla de seguimiento SM-2",
            *rows,
            "",
            "## Qué domina",
            *domina_lines,
            "",
            "## Qué le cuesta / Huecos detectados",
            *huecos_lines,
            "",
            "## Fallos recientes (para re-preguntar)",
            *errores_globales,
            "",
            "## Aciertos confirmados",
            *aciertos_lines,
            "",
        ]
    )
    escribir_texto_atomico(PERFIL_MD, nuevo_perfil)


def inicializar_desde_perfil_legacy(estado: dict[str, Any], hoy: dt.date | None = None) -> dict[str, Any]:
    """Siembra el estado inicial de las notas ya trabajadas antes de existir estado_estudio.json."""
    fecha_base = hoy or _hoy()
    if estado.get("historial_evaluaciones"):
        return estado

    # Datos verificados de Perfil-Yeltsin.md previo (pp. 1–5 Castillo trabajadas; pp. xxii Zill vistas)
    semilla = [
        ("Cuerpo-Real-vs-Ideal", 3, "2026-11-17", "2026-11-18", "ERROR_CONCEPTUAL", "Duda entre cuerpo compuesto vs. homogéneo y clases a.1/a.2"),
        ("Esfuerzo-Promedio-y-en-un-Punto", 3, "2026-11-17", "2026-11-18", "ERROR_GEOMETRICO", "Invirtió orientación paralelo vs. perpendicular entre σ_n y σ_t"),
        ("Formula-Esfuerzo-en-un-Punto", 3, "2026-11-16", "2026-11-19", None, None),
        ("Estado-de-Esfuerzo-en-un-Punto", 2, "2026-11-16", "2026-11-18", None, None),
        ("Que-es-el-Calculo", 3, "2026-11-17", "2026-11-20", None, None),
        ("Analisis-Infinitesimal-y-Tangentes", 3, "2026-11-17", "2026-11-20", None, None),
        ("Metodo-de-Fermat-y-Principio-de-Cavalieri", 3, "2026-11-17", "2026-11-20", None, None),
        ("Subtangente-y-Teorema-Fundamental-de-Barrow", 3, "2026-11-17", "2026-11-20", None, None),
        ("Formula-Teorema-del-Binomio-Newton", 3, "2026-11-17", "2026-11-20", None, None),
    ]
    temas = estado.get("temas", {})
    for slug, niv, ult, prox, err_t, err_d in semilla:
        if slug not in temas:
            continue
        t = temas[slug]
        if t.get("nivel_dominio", 0) == 0 and t.get("ultimo_repaso") is None:
            t["nivel_dominio"] = niv
            t["repeticiones"] = 1
            t["intervalo_dias"] = 1 if prox <= fecha_base.isoformat() else 3
            t["ultimo_repaso"] = ult
            t["proximo_repaso"] = prox
            t["aciertos"] = 1
            if err_t and err_d:
                t["errores_recientes"] = [{"fecha": ult, "tipo": err_t, "detalle": err_d}]
    return estado


def main() -> int:
    parser = argparse.ArgumentParser(description="Gestor de estado SM-2 y sincronización Obsidian de JADE.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sync = sub.add_parser("sync", help="Sincroniza bóveda <-> estado_estudio.json <-> Perfil-Yeltsin.md.")
    p_sync.add_argument("--seed-legacy", action="store_true", help="Siembra datos iniciales desde sesiones previas.")

    p_reg = sub.add_parser("registrar", help="Registra evaluación SM-2 para un tema.")
    p_reg.add_argument("slug", help="Nombre de la nota (sin .md).")
    p_reg.add_argument("--calidad", type=int, required=True, help="Calidad SM-2 (0..5).")
    p_reg.add_argument("--error-tipo", help="Categoría de error (ej. ERROR_CONVENCION_TRANSPUESTA).")
    p_reg.add_argument("--error-detalle", help="Descripción breve del error detectado.")
    p_reg.add_argument("--fecha", help="Fecha ISO YYYY-MM-DD (por defecto hoy).")

    p_pre = sub.add_parser("prerrequisitos", help="Verifica si un tema tiene sus prerrequisitos dominados (recursivo).")
    p_pre.add_argument("slug", help="Nombre de la nota objetivo.")
    p_pre.add_argument("--umbral", type=int, default=3, help="Nivel mínimo requerido (defecto 3).")
    p_pre.add_argument("--solo-directos", action="store_true", help="Revisa únicamente prerrequisitos de primer nivel.")

    p_pend = sub.add_parser("pendientes", help="Lista temas con repaso vencido.")
    p_pend.add_argument("--fecha", help="Fecha ISO YYYY-MM-DD (por defecto hoy).")

    p_plan = sub.add_parser("plan-hoy", help="Genera el plan diario priorizado (SM-2, errores, temas desbloqueados y libros).")
    p_plan.add_argument("--fecha", help="Fecha ISO YYYY-MM-DD (por defecto hoy).")
    p_plan.add_argument("--umbral", type=int, default=3, help="Nivel mínimo para desbloquear temas (defecto 3).")

    p_avz = sub.add_parser("avanzar-libro", help="Actualiza la página estudiada juntos ('Aprender Conmigo') de un libro.")
    p_avz.add_argument("libro", help="Slug o nombre corto del libro (ej. Castillo, Torres, Zill, Shames).")
    p_avz.add_argument("--pagina-estudio", type=int, required=True, help="Última página estudiada con Yeltsin.")
    p_avz.add_argument("--ultima-archivada", type=int, help="Opcional: última página transcrita/archivada.")
    p_avz.add_argument("--fecha", help="Fecha ISO YYYY-MM-DD (por defecto hoy).")

    asegurar_utf8_stdio()
    args = parser.parse_args()
    with bloqueo_archivo(STATE_LOCK_FILE):
        estado = cargar_estado()
        sincronizar_desde_boveda(estado)

        if args.cmd == "avanzar-libro":
            f = _hoy(args.fecha)
            res_avz = avanzar_libro(
                args.libro,
                pagina_estudio=args.pagina_estudio,
                ultima_archivada=args.ultima_archivada,
                estado=estado,
                fecha=f,
            )
            guardar_estado(estado)
            sincronizar_obsidian(estado, fecha=f)
            try:
                import indexar_boveda

                indexar_boveda.sincronizar_artefactos_boveda()
            except Exception:
                pass
            print(json.dumps(res_avz, ensure_ascii=False, indent=2))
            return 0

        if args.cmd == "sync":
            if args.seed_legacy:
                inicializar_desde_perfil_legacy(estado)
            guardar_estado(estado)
            sincronizar_obsidian(estado)
            try:
                import indexar_boveda

                indexar_boveda.sincronizar_artefactos_boveda()
            except Exception:
                pass
            actualizar_presencia_segura(
                estado="reposo",
                mensaje=f"Bóveda sincronizada ({len(estado['temas'])} temas).",
                origen="jade_state.py",
            )
            print(f"Estado sincronizado: {len(estado['temas'])} temas -> {ESTADO_JSON.name}, {PERFIL_MD.name}, MOCs y RAG v2")
            return 0

        if args.cmd == "registrar":
            f = _hoy(args.fecha)
            res = registrar_evaluacion(
                estado,
                args.slug,
                args.calidad,
                fecha=f,
                error_tipo=args.error_tipo,
                error_detalle=args.error_detalle,
            )
            guardar_estado(estado)
            sincronizar_obsidian(estado, fecha=f)
            try:
                import indexar_boveda

                indexar_boveda.sincronizar_artefactos_boveda()
            except Exception:
                pass
            actualizar_presencia_segura(
                estado="celebrando" if args.calidad >= 4 else "pista",
                mensaje=(
                    f"SM-2 actualizado en {args.slug} "
                    f"(nivel {res['nivel_dominio']}/5, próximo: {res['proximo_repaso']})."
                ),
                tema_slug=args.slug,
                origen="jade_state.py",
            )
            print(json.dumps({"slug": args.slug, **res}, ensure_ascii=False, indent=2))
            return 0

    if args.cmd == "prerrequisitos":
        res = verificar_prerrequisitos(estado, args.slug, umbral=args.umbral, recursivo=not args.solo_directos)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "pendientes":
        res = obtener_pendientes_repaso(estado, fecha=_hoy(args.fecha))
        actualizar_presencia_segura(origen="jade_state.py")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "plan-hoy":
        res = generar_plan_hoy(estado, fecha=_hoy(args.fecha), umbral=args.umbral)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
