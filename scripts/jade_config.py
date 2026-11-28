"""Configuración compartida y contratos de rutas/esquemas para los scripts de JADE."""

from __future__ import annotations

import os
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
AGENT_DIR = WORKSPACE_ROOT / ".agent"
SCRIPTS_DIR = AGENT_DIR / "scripts"
JULIA_ENV_DIR = AGENT_DIR / "julia_env"
LEAN_ENV_DIR = AGENT_DIR / "lean_env"
ELAN_BIN_DIR = Path.home() / ".elan" / "bin"
TMP_DIR = WORKSPACE_ROOT / "_tmp"
TMP_PDF_PAGES_DIR = TMP_DIR / "pdf_pages"
TMP_FOTOS_PREP_DIR = TMP_DIR / "fotos_prep"
PRESENCIA_JSON = TMP_DIR / "jade_presencia.json"
RAG_SQLITE_DB = TMP_DIR / "jade_rag.sqlite"
STATE_LOCK_FILE = TMP_DIR / "jade_state.lock"
ESQUEMAS_HTML_DIR = WORKSPACE_ROOT / "esquemas_html"
ESQUEMAS_TEMAS_DIR = ESQUEMAS_HTML_DIR / "temas"
ANIMACIONES_DIR = WORKSPACE_ROOT / "animaciones"
LIBROS_DIR = WORKSPACE_ROOT / "libros"
APPS_DIR = WORKSPACE_ROOT / "apps"
COMPANION_DIR = APPS_DIR / "jade_companion"

# Estado del asistente gráfico JADE Companion (en pausa temporal, sin borrar código).
# Cambiar a True o exportar JADE_COMPANION_ENABLED=1 para reactivar hooks y presencia visual.
COMPANION_ENABLED = False


def asegurar_utf8_stdio() -> None:
    """Garantiza salida UTF-8 en consolas y subprocesos desatendidos en Windows."""
    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except Exception:
                pass


def companion_activo() -> bool:
    """Devuelve True si el asistente gráfico JADE Companion está habilitado."""
    env_val = os.environ.get("JADE_COMPANION_ENABLED")
    if env_val is not None:
        return env_val.strip().lower() in ("1", "true", "yes", "on")
    return COMPANION_ENABLED


def _resolver_vault_root() -> Path:
    raw = os.environ.get("JADE_VAULT_ROOT", str(WORKSPACE_ROOT / "vault"))
    if os.name == "posix" and len(raw) >= 3 and raw[1:3] in (":\\", ":/"):
        drive = raw[0].lower()
        tail = raw[3:].replace("\\", "/")
        return Path(f"/mnt/{drive}/{tail}")
    return Path(raw)


VAULT_ROOT = _resolver_vault_root()
CONOCIMIENTO_DIR = VAULT_ROOT / "Conocimiento"
CONCEPTOS_DIR = CONOCIMIENTO_DIR / "Conceptos"
FORMULAS_DIR = CONOCIMIENTO_DIR / "Formulas"
LIBROS_VAULT_DIR = CONOCIMIENTO_DIR / "Libros"
CONTENIDO_DIR = LIBROS_VAULT_DIR / "Contenido"
PERSONAJES_DIR = CONOCIMIENTO_DIR / "Personajes"
PROCEDIMIENTOS_DIR = CONOCIMIENTO_DIR / "Procedimientos"
MATERIAS_DIR = CONOCIMIENTO_DIR / "Materias"
PLANTILLAS_VAULT_DIR = CONOCIMIENTO_DIR / "_Plantillas"
ASSETS_VAULT_DIR = CONOCIMIENTO_DIR / "Assets"
ESQUEMAS_VAULT_DIR = ASSETS_VAULT_DIR / "Esquemas"

INDICE_MD = VAULT_ROOT / "00-Indice.md"
GLOSARIO_MD = CONOCIMIENTO_DIR / "Glosario-y-Simbologia.md"
ERRATAS_MD = CONOCIMIENTO_DIR / "Erratas-de-Libros.md"
MOC_SINAPSIS_MD = MATERIAS_DIR / "MOC-Sinapsis.md"
PERFIL_MD = VAULT_ROOT / "Usuario" / "Perfil-Yeltsin.md"
ESTADO_JSON = VAULT_ROOT / "Usuario" / "estado_estudio.json"
INDICE_SEMANTICO_JSON = TMP_DIR / "jade_indice_semantico.json"
BASE_PANEL_FILE = CONOCIMIENTO_DIR / "JADE-Panel.base"

# Esquema YAML unificado para notas de conocimiento (Conceptos, Formulas, Procedimientos)
KNOWLEDGE_YAML_ORDER = [
    "tipo",
    "materia",
    "aliases",
    "fuente_libro",
    "capitulo_pagina",
    "prerrequisitos",
    "conecta_con",
    "estado_fuente",
    "esquema_visual",
    "dominio_usuario",
    "proximo_repaso",
    "fecha",
]

PERSONAJE_YAML_ORDER = [
    "tipo",
    "aliases",
    "epoca",
    "areas",
    "fuente_libro",
    "conecta_con",
    "estado_fuente",
]

LIBRO_YAML_ORDER = [
    "tipo",
    "materia",
    "aliases",
    "autores",
    "anio",
    "formato",
    "archivo_pdf",
    "offset_pdf",
    "archivo_contenido",
    "pagina_actual_estudio",
    "ultima_pagina_archivada",
    "estado_fuente",
]

CONTENIDO_YAML_ORDER = [
    "tipo",
    "materia",
    "aliases",
    "fuente_libro",
    "autores",
    "anio",
    "rango_paginas",
    "estado_fuente",
]
