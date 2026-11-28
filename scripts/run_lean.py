"""Ejecutor unificado de Lean 4 para JADE (verificación formal de teoremas e identidades).

Rechaza cualquier prueba incompleta (`sorry` / `admit`) para garantizar rigor formal real.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from jade_config import ELAN_BIN_DIR, LEAN_ENV_DIR, asegurar_utf8_stdio
from jade_presencia import actualizar_presencia_segura

PATRON_TRAMPA = re.compile(r"\b(sorry|admit)\b")


def _quitar_comentarios_lean(codigo: str) -> str:
    """Elimina comentarios `-- ...` y bloques `/- ... -/` antes de auditar `sorry`/`admit`."""
    sin_bloques = re.sub(r"/-.*?-/", "", codigo, flags=re.DOTALL)
    sin_lineas = re.sub(r"--[^\n]*", "", sin_bloques)
    return sin_lineas


def resolver_binario_lean(nombre: str = "lean") -> str:
    """Busca `lean` o `lake` en PATH o en `~/.elan/bin`."""
    en_path = shutil.which(nombre)
    if en_path:
        return en_path
    ext = ".exe" if os.name == "nt" else ""
    candidato = ELAN_BIN_DIR / f"{nombre}{ext}"
    if candidato.exists():
        return str(candidato)
    raise FileNotFoundError(
        f"No se encontró `{nombre}` en PATH ni en {ELAN_BIN_DIR}. Instala Lean 4 vía elan."
    )


def ejecutar_lean(script_path: str | Path, args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    """Verifica formalmente un archivo `.lean` con el kernel de Lean 4 y audita cero `sorry`."""
    ruta = Path(script_path).resolve()
    if not ruta.exists():
        raise FileNotFoundError(f"Archivo Lean no encontrado: {ruta}")

    codigo = ruta.read_text(encoding="utf-8")
    codigo_limpio = _quitar_comentarios_lean(codigo)
    m = PATRON_TRAMPA.search(codigo_limpio)
    if m:
        return subprocess.CompletedProcess(
            args=[str(ruta)],
            returncode=3,
            stdout="",
            stderr=f"ERROR FORMAL: Se detectó `{m.group(1)}` en {ruta.name}. Toda prueba en JADE debe ser completa.\n",
        )

    lean_bin = resolver_binario_lean("lean")
    extra = args or []

    env = os.environ.copy()
    if str(ELAN_BIN_DIR) not in env.get("PATH", ""):
        env["PATH"] = f"{ELAN_BIN_DIR}{os.pathsep}{env.get('PATH', '')}"
    if LEAN_ENV_DIR.exists():
        lean_path_actual = env.get("LEAN_PATH", "")
        env["LEAN_PATH"] = (
            f"{LEAN_ENV_DIR}{os.pathsep}{lean_path_actual}" if lean_path_actual else str(LEAN_ENV_DIR)
        )

    actualizar_presencia_segura(
        estado="calculando",
        mensaje=f"Verificando prueba formal en Lean 4 ({ruta.name})...",
        origen="run_lean.py",
    )

    cmd = [lean_bin, str(ruta), *extra]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)

    if res.returncode == 0:
        actualizar_presencia_segura(
            estado="reposo",
            mensaje=f"Prueba formal verificada en Lean 4 ({ruta.name}).",
            origen="run_lean.py",
        )
    else:
        actualizar_presencia_segura(
            estado="pista",
            mensaje=f"Fallo en verificación formal Lean 4 ({ruta.name}): código {res.returncode}.",
            origen="run_lean.py",
        )
    return res


def main() -> int:
    asegurar_utf8_stdio()
    if len(sys.argv) < 2:
        print("Uso: python .agent/scripts/run_lean.py <archivo.lean> [args...]", file=sys.stderr)
        return 2
    res = ejecutar_lean(sys.argv[1], sys.argv[2:])
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if res.returncode == 0 and not res.stdout.strip():
        print(f"LEAN4_OK: {Path(sys.argv[1]).name} verificado formalmente (0 errores, 0 sorry).")
    return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
