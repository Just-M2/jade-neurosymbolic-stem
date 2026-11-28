"""Hook de ciclo de vida de Antigravity para sincronizar automáticamente JADE Companion."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from jade_config import PRESENCIA_JSON, WORKSPACE_ROOT, companion_activo
from jade_presencia import INBOX_JSON, _escribir_atomico, actualizar_presencia_segura, cargar_presencia

_PAT_CODE_FENCE = re.compile(r"```.*?```", flags=re.S)
_PAT_MATH_DOLLAR = re.compile(r"\$\$(.+?)\$\$", flags=re.S)
_PAT_MATH_BRACKET = re.compile(r"\\\[(.+?)\\\]", flags=re.S)


def _asegurar_ventana_activa(port: int = 8765) -> None:
    """Si JADE Companion no está escuchando en localhost, la lanza desacoplada en segundo plano."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.12):
            return
    except OSError:
        pass

    try:
        app_py = WORKSPACE_ROOT / "apps" / "jade_companion" / "companion_app.py"
        if not app_py.exists():
            return
        pyw_candidate = Path(sys.executable).with_name("pythonw.exe")
        py_exe = (
            str(pyw_candidate)
            if pyw_candidate.exists()
            else (shutil.which("pythonw") or sys.executable)
        )
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(
            [py_exe, str(app_py)],
            cwd=str(WORKSPACE_ROOT),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    except Exception:
        pass


def _fue_actualizado_por_script_reciente(presencia: dict[str, Any], ventana_seg: float = 15.0) -> bool:
    origen = str(presencia.get("origen") or "")
    if not origen or origen in ("inicial", "hook:PreInvocation", "hook:Stop"):
        return False
    ts_raw = presencia.get("timestamp")
    if not ts_raw:
        return False
    try:
        ahora = dt.datetime.now().astimezone()
        ts = dt.datetime.fromisoformat(str(ts_raw))
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=ahora.tzinfo)
        return (ahora - ts).total_seconds() <= ventana_seg
    except Exception:
        return False


def _leer_ultima_respuesta(transcript_path: str | None) -> str:
    if not transcript_path:
        return ""
    p = Path(transcript_path)
    if not p.is_file():
        return ""

    full_p = p.with_name("transcript_full.jsonl")
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    target_idx: int | None = None
    target_content = ""
    truncated = False

    for idx in range(len(lines) - 1, -1, -1):
        line = lines[idx].strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("type") == "PLANNER_RESPONSE":
            content = str(obj.get("content") or "").strip()
            if content:
                target_idx = idx
                target_content = content
                truncated = "content" in (obj.get("truncated_fields") or [])
                break

    if truncated and full_p.is_file() and target_idx is not None:
        try:
            full_lines = full_p.read_text(encoding="utf-8", errors="replace").splitlines()
            if target_idx < len(full_lines):
                full_obj = json.loads(full_lines[target_idx])
                full_content = str(full_obj.get("content") or "").strip()
                if full_content:
                    return full_content
        except Exception:
            pass

    return target_content


def _limpiar_texto_plano(raw: str, max_len: int = 110) -> str:
    txt = _PAT_CODE_FENCE.sub(" ", raw)
    txt = _PAT_MATH_DOLLAR.sub(" ", txt)
    txt = _PAT_MATH_BRACKET.sub(" ", txt)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"[#>*`*_]+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    if not txt:
        return ""
    m = re.match(r"(.+?[.!?])(?:\s|$)", txt)
    primera = m.group(1).strip() if m else txt
    if len(primera) > max_len:
        primera = primera[: max_len - 1].rstrip() + "…"
    return primera


def _extraer_ecuacion_y_contexto(texto: str) -> tuple[str | None, str]:
    sin_codigo = _PAT_CODE_FENCE.sub(" ", texto)
    m = _PAT_MATH_DOLLAR.search(sin_codigo) or _PAT_MATH_BRACKET.search(sin_codigo)
    ecuacion = None
    if m:
        candidata = " ".join(m.group(1).split()).strip()
        if 0 < len(candidata) <= 220:
            ecuacion = candidata
    frase = _limpiar_texto_plano(sin_codigo)
    return ecuacion, frase


def _consumir_inbox(inbox_ruta: Path = INBOX_JSON) -> list[str]:
    if not inbox_ruta.is_file():
        return []
    try:
        raw = json.loads(inbox_ruta.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            return []
        lineas = [
            f"- [{m.get('timestamp', '')}] {m.get('texto', '')}"
            for m in raw
            if isinstance(m, dict) and str(m.get("texto") or "").strip() and not m.get("sincronizado")
        ]
        if lineas:
            _escribir_atomico(inbox_ruta, [])
        return lineas
    except Exception:
        return []


def procesar_evento(
    payload: dict[str, Any],
    ruta_presencia: Path = PRESENCIA_JSON,
    inbox_ruta: Path = INBOX_JSON,
) -> dict[str, Any]:
    """Procesa eventos PreInvocation y Stop del ciclo de Antigravity."""
    event = str(payload.get("hookEventName") or "")

    # Cuando el asistente gráfico está en pausa temporal, el hook no lanza ventanas ni escribe estado.
    if not companion_activo():
        return {"decision": "allow"} if event == "Stop" else {}

    # Cuando JADE Companion gestiona directamente el proceso agy CLI,
    # los eventos de streaming ya controlan la UI en tiempo real sin sobrescribirla.
    if os.environ.get("JADE_COMPANION_MANAGED") == "1":
        return {"decision": "allow"} if event == "Stop" else {}

    if event == "PreInvocation":
        _asegurar_ventana_activa()
        actualizar_presencia_segura(
            estado="calculando",
            mensaje="Pensando...",
            origen="hook:PreInvocation",
            vista_sugerida="avatar",
            ruta=ruta_presencia,
        )
        lineas = _consumir_inbox(inbox_ruta=inbox_ruta)
        if lineas:
            return {
                "injectSteps": [
                    {
                        "systemMessage": {
                            "systemMessage": (
                                "Mensajes recientes enviados por Yeltsin desde la ventana JADE Companion:\n"
                                + "\n".join(lineas)
                            )
                        }
                    }
                ]
            }
        return {}

    if event == "Stop":
        pres = cargar_presencia(ruta=ruta_presencia)
        if not _fue_actualizado_por_script_reciente(pres):
            respuesta = _leer_ultima_respuesta(payload.get("transcriptPath"))
            ecuacion, frase = _extraer_ecuacion_y_contexto(respuesta)
            if ecuacion:
                actualizar_presencia_segura(
                    estado="pizarron",
                    mensaje=frase or "Ecuación en pizarrón.",
                    formula_latex=ecuacion,
                    origen="hook:Stop",
                    vista_sugerida="formula",
                    ruta=ruta_presencia,
                )
            else:
                actualizar_presencia_segura(
                    estado="reposo",
                    mensaje=frase or "Lista para continuar.",
                    origen="hook:Stop",
                    vista_sugerida="avatar",
                    ruta=ruta_presencia,
                )
        return {"decision": "allow"}

    return {}


def main() -> int:
    event = ""
    try:
        raw = sys.stdin.read().strip()
        payload = json.loads(raw) if raw else {}
        event = str(payload.get("hookEventName") or "")
        out = procesar_evento(payload)
        print(json.dumps(out, ensure_ascii=False))
    except Exception:
        fallback = {"decision": "allow"} if event == "Stop" else {}
        print(json.dumps(fallback))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
