"""Autopilot reactivo de ciclo de vida para JADE (cero fricción: PDFs, fotos, YAML, RAG, FSRS y Sinapsis)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPTS_DIR.parents[1]
INGESTA_SCRIPTS = WORKSPACE_ROOT / ".agent" / "skills" / "ingestar-libro" / "scripts"
for _p in (str(SCRIPTS_DIR), str(INGESTA_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from jade_config import (
    CONOCIMIENTO_DIR,
    LIBROS_DIR,
    STATE_LOCK_FILE,
    TMP_DIR,
    asegurar_utf8_stdio,
)
from yaml_utils import bloqueo_archivo, escribir_texto_atomico

AUTOPILOT_STAMP_JSON = TMP_DIR / "jade_autopilot_stamp.json"
_PAT_RUTA_IMAGEN = re.compile(
    r'([A-Za-z]:[\\/][^\s"\'<>|]+?\.(?:jpg|jpeg|png|webp))\b',
    re.IGNORECASE,
)


def _calcular_huella_actual(
    libros_dir: Path = LIBROS_DIR,
    conocimiento_dir: Path = CONOCIMIENTO_DIR,
) -> dict[str, Any]:
    """Calcula en pocos milisegundos la huella de PDFs en libros/ y notas Markdown en Conocimiento/."""
    pdfs: list[list[Any]] = []
    if libros_dir.is_dir():
        for p in sorted(libros_dir.rglob("*.pdf")):
            if p.is_file():
                st = p.stat()
                pdfs.append([p.name, st.st_mtime_ns, st.st_size])

    md_count = 0
    md_max_mtime = 0
    if conocimiento_dir.is_dir():
        for m in conocimiento_dir.rglob("*.md"):
            if "_Plantillas" in m.parts:
                continue
            try:
                st_m = m.stat()
            except OSError:
                continue
            md_count += 1
            if st_m.st_mtime_ns > md_max_mtime:
                md_max_mtime = st_m.st_mtime_ns

    return {
        "pdfs": pdfs,
        "md_count": md_count,
        "md_max_mtime_ns": md_max_mtime,
    }


def _cargar_huella_previa(stamp_path: Path = AUTOPILOT_STAMP_JSON) -> dict[str, Any] | None:
    if not stamp_path.is_file():
        return None
    try:
        return json.loads(stamp_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _guardar_huella(huella: dict[str, Any], stamp_path: Path = AUTOPILOT_STAMP_JSON) -> None:
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    escribir_texto_atomico(stamp_path, json.dumps(huella, ensure_ascii=False, indent=2) + "\n")


def ejecutar_cascada_sincronizacion(
    stamp_path: Path = AUTOPILOT_STAMP_JSON,
    forzar: bool = False,
) -> dict[str, Any]:
    """Ejecuta la sincronización integral automática solo si cambió algún PDF o nota (o si forzar=True)."""
    huella_ini = _calcular_huella_actual()
    prev = _cargar_huella_previa(stamp_path)
    if not forzar and prev == huella_ini:
        return {"sincronizado": False, "en_cache_o1": True, "pdfs_nuevos": []}

    import indexar_boveda
    import jade_state
    import jade_vectores_pdf

    with bloqueo_archivo(STATE_LOCK_FILE):
        pdf_res = jade_vectores_pdf.sincronizar_pdfs_sqlite()
        indexar_boveda.normalizar_yaml_boveda()
        est = jade_state.cargar_estado()
        jade_state.sincronizar_desde_boveda(est)
        jade_state.guardar_estado(est)
        jade_state.sincronizar_obsidian(est)
        art_res = indexar_boveda.sincronizar_artefactos_boveda()

    # Guardar la huella resultante tras regenerar MOCs/fichas para no re-disparar en el siguiente turno
    huella_fin = _calcular_huella_actual()
    _guardar_huella(huella_fin, stamp_path)

    nuevos = pdf_res.get("auto_registrados") or (art_res.get("pdfs_sqlite") or {}).get("auto_registrados") or []
    return {
        "sincronizado": True,
        "en_cache_o1": False,
        "pdfs_nuevos": nuevos,
        "total_documentos": art_res.get("total_documentos", 0),
    }


def _auto_preparar_fotos_en_prompt(texto_usuario: str) -> list[dict[str, Any]]:
    """Si el mensaje menciona rutas locales a fotos de páginas, ejecuta la mejora óptica en automático."""
    if not texto_usuario:
        return []
    import ingestar_pagina

    salidas: list[dict[str, Any]] = []
    vistas: set[Path] = set()
    for match in _PAT_RUTA_IMAGEN.finditer(texto_usuario):
        cand = Path(match.group(1))
        if not cand.is_file():
            continue
        res_p = cand.resolve()
        if res_p in vistas or TMP_DIR.resolve() in res_p.parents:
            continue
        vistas.add(res_p)
        try:
            prep = ingestar_pagina.preparar_foto_libro(res_p)
            salidas.append(
                {
                    "origen": str(res_p),
                    "doble_pagina": prep["doble_pagina_detectada"],
                    "pngs_mejorados": [s["archivo"] for s in prep["salidas"]],
                }
            )
        except Exception:
            pass
    return salidas


def procesar_evento_autopilot(
    payload: dict[str, Any],
    stamp_path: Path = AUTOPILOT_STAMP_JSON,
) -> dict[str, Any]:
    """Procesa eventos SessionStart, PreInvocation y Stop del ciclo de Antigravity."""
    event = str(payload.get("hookEventName") or "")

    if event == "Stop":
        ejecutar_cascada_sincronizacion(stamp_path=stamp_path, forzar=False)
        return {"decision": "allow"}

    sync_res = ejecutar_cascada_sincronizacion(stamp_path=stamp_path, forzar=False)
    mensajes_sistema: list[str] = []

    for lib_nuevo in sync_res.get("pdfs_nuevos") or []:
        mensajes_sistema.append(
            f"[JADE Autopilot] Nuevo libro PDF detectado, registrado en Obsidian e indexado en SQLite automáticamente: "
            f"{lib_nuevo['slug']} ({lib_nuevo['materia']}, {lib_nuevo['paginas_pdf']} pp., offset_pdf={lib_nuevo['offset_pdf']})."
        )

    if event == "SessionStart":
        import jade_state

        est = jade_state.cargar_estado()
        jade_state.sincronizar_desde_boveda(est)
        plan = jade_state.generar_plan_hoy(est)
        fronteras = ", ".join(
            f"{lb['slug']}: p.{lb['pagina_actual_estudio']} estudiada / p.{lb['ultima_pagina_archivada']} archivada"
            for lb in plan.get("avance_libros", [])
        )
        mensajes_sistema.append(
            f"[JADE Autopilot · Estado vivo sincronizado] {plan['resumen_sugerido']} | Frontera libros: {fronteras}."
        )

    if event == "PreInvocation":
        fotos_prep = _auto_preparar_fotos_en_prompt(str(payload.get("lastUserInput") or ""))
        for fp in fotos_prep:
            mensajes_sistema.append(
                f"[JADE Autopilot] Foto de libro preprocesada automáticamente (CLAHE + deskew): {', '.join(fp['pngs_mejorados'])}."
            )

    if mensajes_sistema:
        return {
            "injectSteps": [
                {
                    "systemMessage": {
                        "systemMessage": "\n".join(mensajes_sistema),
                    }
                }
            ]
        }
    return {}


def main() -> int:
    asegurar_utf8_stdio()
    try:
        raw = sys.stdin.read().strip()
        payload = json.loads(raw) if raw else {}
    except Exception:
        payload = {}

    event = str(payload.get("hookEventName") or "")
    try:
        out = procesar_evento_autopilot(payload)
    except Exception:
        out = {"decision": "allow"} if event == "Stop" else {}

    sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
