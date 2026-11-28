"""Utilidades deterministas sin dependencias externas para YAML frontmatter y escritura atómica."""

from __future__ import annotations

import ast
import contextlib
import os
import re
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def escribir_texto_atomico(ruta: Path, contenido: str, encoding: str = "utf-8", max_reintentos: int = 5) -> None:
    """Escribe un archivo de forma atómica con reintento corto ante bloqueos transitorios de lectura."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{ruta.name}.", suffix=".tmp", dir=str(ruta.parent))
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as fh:
            fh.write(contenido)
        ultimo_err: OSError | None = None
        for intento in range(max(1, max_reintentos)):
            try:
                os.replace(tmp_name, ruta)
                ultimo_err = None
                break
            except PermissionError as exc:
                ultimo_err = exc
                time.sleep(0.04 * (2**intento))
        if ultimo_err is not None:
            raise ultimo_err
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


@contextlib.contextmanager
def bloqueo_archivo(ruta_lock: Path, timeout: float = 5.0) -> Iterator[None]:
    """Serializa operaciones concurrentes sobre archivos de estado compartidos."""
    ruta_lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        from filelock import FileLock

        lock = FileLock(str(ruta_lock), timeout=timeout)
        with lock:
            yield
        return
    except Exception:
        pass
    yield


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Separa el bloque YAML inicial (si existe) del cuerpo del documento Markdown.

    Soporta escalares (str, int, float, bool, null), listas inline `[...]` y listas en bloque `- item`.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return {}, text

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, text

    meta: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw in lines[1:end_idx]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            item_raw = stripped[2:].strip()
            if not isinstance(meta.get(current_list_key), list):
                meta[current_list_key] = []
            meta[current_list_key].append(_parse_scalar_or_list(item_raw))
            continue
        current_list_key = None
        if ":" not in stripped:
            continue
        key, val_raw = stripped.split(":", 1)
        k = key.strip()
        v_str = val_raw.strip()
        if v_str == "":
            # Puede ser null o el inicio de una lista en bloque `- item`
            meta[k] = None
            current_list_key = k
        else:
            meta[k] = _parse_scalar_or_list(v_str)

    body = "".join(lines[end_idx + 1 :]).lstrip("\r\n")
    return meta, body


def _unescape_dquote(s: str) -> str:
    return s.replace('\\"', '"').replace("\\\\", "\\")


def _parse_scalar_or_list(val: str) -> Any:
    if val == "" or val.lower() in ("null", "~"):
        return None
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.startswith("[") and val.endswith("]"):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except (ValueError, SyntaxError):
            inner = val[1:-1].strip()
            if not inner:
                return []
            return [_unescape_dquote(x.strip().strip('"').strip("'")) for x in inner.split(",") if x.strip()]
    if re.fullmatch(r"-?\d+", val):
        return int(val)
    if re.fullmatch(r"-?\d+\.\d+", val):
        return float(val)
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return _unescape_dquote(val[1:-1])
    if val.startswith("'") and val.endswith("'") and len(val) >= 2:
        return val[1:-1].replace("''", "'")
    return val


def _format_value(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, list):
        items = ", ".join(f'"{_escape_dquote(str(item))}"' for item in val)
        return f"[{items}]"
    s = str(val)
    if s == "":
        return '""'
    if any(ch in s for ch in (":", "[", "]", "{", "}", "#", '"', "—", "·")) or s.startswith("[["):
        return f'"{_escape_dquote(s)}"'
    return s


def _escape_dquote(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def dump_frontmatter(meta: dict[str, Any], preferred_order: list[str] | None = None) -> str:
    """Serializa un diccionario plano de propiedades en un bloque YAML estable."""
    keys: list[str] = []
    if preferred_order:
        for k in preferred_order:
            if k in meta:
                keys.append(k)
    for k in meta:
        if k not in keys:
            keys.append(k)

    lines = ["---"]
    for k in keys:
        lines.append(f"{k}: {_format_value(meta[k])}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def update_markdown_frontmatter(
    text: str,
    updates: dict[str, Any],
    preferred_order: list[str] | None = None,
) -> str:
    """Actualiza claves YAML preservando intacto el cuerpo del Markdown."""
    meta, body = parse_frontmatter(text)
    meta.update(updates)
    return dump_frontmatter(meta, preferred_order=preferred_order) + body
