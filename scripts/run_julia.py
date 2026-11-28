"""Ejecutor unificado de Julia para JADE con detección automática de DaemonMode."""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

from jade_config import JULIA_ENV_DIR
from jade_presencia import actualizar_presencia_segura


def daemon_activo(host: str = "127.0.0.1", port: int = 3000, timeout: float = 0.25) -> bool:
    """Comprueba rápidamente si DaemonMode escucha en el puerto configurado."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ejecutar_julia(script_path: str | Path, args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    """Ejecuta un script Julia usando DaemonMode si está activo o `--project` reproducible."""
    ruta = Path(script_path).resolve()
    if not ruta.exists():
        raise FileNotFoundError(f"Script Julia no encontrado: {ruta}")
    extra = args or []

    actualizar_presencia_segura(
        estado="calculando",
        mensaje=f"Calculando en Julia ({ruta.name})...",
        origen="run_julia.py",
    )

    res: subprocess.CompletedProcess[str] | None = None
    if daemon_activo():
        cmd = [
            "julia",
            "--startup-file=no",
            "-e",
            f'using DaemonMode; runargs("{ruta.as_posix()}")',
            "--",
            *extra,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)

    if res is None or res.returncode != 0:
        cmd = [
            "julia",
            "--startup-file=no",
            f"--project={JULIA_ENV_DIR}",
            str(ruta),
            *extra,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)

    if res.returncode == 0:
        actualizar_presencia_segura(
            estado="reposo",
            mensaje=f"Cálculo en Julia completado ({ruta.name}).",
            origen="run_julia.py",
        )
    else:
        actualizar_presencia_segura(
            estado="pista",
            mensaje=f"Revisa el script de Julia ({ruta.name}): código {res.returncode}.",
            origen="run_julia.py",
        )
    return res


def main() -> int:
    if len(sys.argv) < 2:
        print("Uso: python run_julia.py <script.jl> [args...]", file=sys.stderr)
        return 2
    res = ejecutar_julia(sys.argv[1], sys.argv[2:])
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
