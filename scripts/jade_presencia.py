"""Puente de estado, presencia visual, chat rápido local y ejecutor autónomo de acciones para JADE Companion."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import tempfile
import unicodedata
import urllib.parse
from pathlib import Path
from typing import Any

from jade_config import (
    APPS_DIR,
    ASSETS_VAULT_DIR,
    CONOCIMIENTO_DIR,
    ESQUEMAS_HTML_DIR,
    ESTADO_JSON,
    PRESENCIA_JSON,
    TMP_DIR,
    VAULT_ROOT,
    WORKSPACE_ROOT,
    companion_activo,
)

INBOX_JSON = TMP_DIR / "jade_inbox.json"
ESTADOS_VALIDOS = frozenset({"reposo", "calculando", "pizarron", "celebrando", "pista"})
VISTAS_VALIDAS = frozenset({"avatar", "formula", "codigo", "concepto", "ejercicio", "esquema", "animacion"})
ACCIONES_VALIDAS = ("open_obsidian", "launch_jade_lab", "start_julia_daemon", "audit_vault")
DEFAULT_FORMULA_LATEX = r"\vec{s}_u = (\mathbf{s})\,\hat{u}"

_FORMULAS_CLAVE: list[tuple[tuple[str, ...], str, str, str]] = [
    (
        ("principales", "invariante", "invariantes", "eigenvalor", "eigenvalores"),
        r"\det(\mathbf{S} - \sigma\mathbf{I}) = -\sigma^3 + I_1\sigma^2 - I_2\sigma + I_3 = 0",
        r"Polinomio característico para esfuerzos principales $\sigma_1 \ge \sigma_2 \ge \sigma_3$ e invariantes $I_1, I_2, I_3$.",
        "Formula-Esfuerzos-Principales",
    ),
    (
        ("cauchy", "tensor", "tetraedro"),
        r"\vec{s}_u = (\mathbf{s})\,\hat{u}, \quad \sigma_n = \vec{s}_u \cdot \hat{u}",
        r"Ec. (4.7): el tensor $\mathbf{S}$ proyecta la normal $\hat{u}$ en el vector esfuerzo $\vec{s}_u$.",
        "Formula-Tensor-Esfuerzo-Cauchy",
    ),
    (
        ("esfuerzo en un punto", "esfuerzo promedio", "area tiende a cero", "limite del esfuerzo"),
        r"\vec{s} = \lim_{\Delta A \to 0} \frac{\Delta \vec{F}}{\Delta A}",
        r"El esfuerzo en un punto $\vec{s}$ es el límite de $\Delta\vec{F}/\Delta A$ cuando $\Delta A \to 0$.",
        "Formula-Esfuerzo-en-un-Punto",
    ),
    (
        ("subtangente", "barrow", "tfc", "teorema fundamental"),
        r"S_t = \frac{F(x)}{F'(x)} \implies F'(x) = f(x)",
        r"Subtangente $S_t$ de Barrow que conecta tangentes con áreas: $F'(x) = f(x)$.",
        "Subtangente-y-Teorema-Fundamental-de-Barrow",
    ),
    (
        ("binomio", "newton"),
        r"(1 + x)^r = 1 + rx + \frac{r(r-1)}{2!}x^2 + \frac{r(r-1)(r-2)}{3!}x^3 + \cdots",
        r"Serie del binomio generalizado de Newton $(1+x)^r$ para exponente real $r$.",
        "Formula-Teorema-del-Binomio-Newton",
    ),
    (
        ("fermat", "adigualdad", "tangente", "pendiente"),
        r"m_{\text{tan}} = \lim_{e \to 0} \frac{f(a+e) - f(a)}{e}",
        r"Método de adigualdad de Fermat para la pendiente $m_{\text{tan}}$ cuando $e \to 0$.",
        "Metodo-de-Fermat-y-Principio-de-Cavalieri",
    ),
]

_INLINE_MATH_MAP: dict[str, str] = {
    "{s_u} = (s){u}": r"$\vec{s}_u = (\mathbf{s})\,\hat{u}$",
    "-s_u^3 + I1 s_u^2 - I2 s_u + I3 = 0": r"$-s_u^3 + I_1 s_u^2 - I_2 s_u + I_3 = 0$",
    "det(S - σI) = 0": r"$\det(\mathbf{S} - \sigma\mathbf{I}) = 0$",
    "||s_t|| = ||s_u - s_n u||": r"$\|\vec{s}_t\| = \|\vec{s}_u - \sigma_n\hat{u}\|$",
    "s_n = s_u · u": r"$\sigma_n = \vec{s}_u \cdot \hat{u}$",
    "σ1 >= σ2 >= σ3": r"$\sigma_1 \ge \sigma_2 \ge \sigma_3$",
    "(I1, I2, I3)": r"$(I_1, I_2, I_3)$",
    "(σ1, σ2, σ3)": r"$(\sigma_1, \sigma_2, \sigma_3)$",
    "||s_t||": r"$\|\vec{s}_t\|$",
    "||v||": r"$\|\vec{v}\|$",
    "S^T": r"$\mathbf{S}^T$",
    "s_u": r"$\vec{s}_u$",
    "s_n": r"$\sigma_n$",
    "σ_n": r"$\sigma_n$",
    "σ_t": r"$\sigma_t$",
    "I1": r"$I_1$",
    "I3": r"$I_3$",
}

_INLINE_MATH_PAT = re.compile(
    "|".join(
        (rf"(?<!\w){re.escape(k)}(?!\w)" if k[0].isalnum() and k[-1].isalnum() else re.escape(k))
        for k in sorted(_INLINE_MATH_MAP, key=len, reverse=True)
    )
)


def _embellecer_math_inline(mensaje: str) -> str:
    """Convierte notación técnica plana a LaTeX inline `$...$` cuando aún no tiene delimitadores."""
    if not mensaje or "$" in mensaje or r"\(" in mensaje:
        return mensaje
    return _INLINE_MATH_PAT.sub(lambda m: _INLINE_MATH_MAP[m.group(0)], mensaje)


def _norm(texto: str) -> str:
    nfd = unicodedata.normalize("NFD", texto.lower())
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").strip()


def _archivo_mas_reciente(carpeta: Path, extensiones: tuple[str, ...], fallback: str | None = None) -> str | None:
    if not carpeta.exists():
        return fallback
    candidatos = [
        p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in extensiones
    ]
    if not candidatos:
        return fallback
    candidatos.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidatos[0].name


def _contar_pendientes_sm2() -> int:
    if not ESTADO_JSON.exists():
        return 0
    try:
        estado = json.loads(ESTADO_JSON.read_text(encoding="utf-8"))
        hoy = dt.date.today().isoformat()
        count = 0
        for info in estado.get("temas", {}).values():
            prox = info.get("proximo_repaso")
            if prox and prox <= hoy:
                count += 1
        return count
    except Exception:
        return 0


def _contar_notas_boveda() -> int:
    if not CONOCIMIENTO_DIR.exists():
        return 0
    try:
        return sum(1 for _ in CONOCIMIENTO_DIR.rglob("*.md"))
    except Exception:
        return 0


def _escribir_atomico(ruta: Path, data: Any) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".presencia_", suffix=".tmp", dir=str(ruta.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, ruta)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass


def _registrar_en_inbox(texto: str, inbox_ruta: Path = INBOX_JSON) -> None:
    mensajes: list[dict[str, Any]] = []
    if inbox_ruta.exists():
        try:
            raw = json.loads(inbox_ruta.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                mensajes = raw
        except Exception:
            mensajes = []
    mensajes.append(
        {
            "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "texto": texto,
            "sincronizado": False,
        }
    )
    _escribir_atomico(inbox_ruta, mensajes[-10:])


def formula_para_ejercicio(ej: dict[str, Any]) -> str:
    """Devuelve una expresión LaTeX representativa para el ejercicio parametrizado."""
    tipo = ej.get("tipo")
    if tipo == "tensor_cauchy":
        return r"\vec{s}_u = \mathbf{S}\,\hat{u}, \quad \sigma_n = \vec{s}_u \cdot \hat{u}"
    if tipo == "esfuerzos_principales":
        return r"\det(\mathbf{S} - \sigma\mathbf{I}) = -\sigma^3 + I_1\sigma^2 - I_2\sigma + I_3 = 0"
    if tipo == "desigualdades_zill":
        expr = str(ej.get("datos", {}).get("expresion", "")).replace("<=", r"\le ").replace(">=", r"\ge ")
        return expr or r"|ax + b| \le c"
    if tipo == "diagnostico_precalculo":
        area = ej.get("area")
        datos = ej.get("datos", {})
        if area == "exponentes":
            return rf"({datos.get('base', 'a')}^{{{datos.get('n', 'n')}}})^{{{datos.get('m', 'm')}}}"
        if area == "recta_perpendicular":
            return rf"m_1 = {datos.get('m1', 'm_1')}, \quad m_1 \cdot m_2 = -1"
        if area == "trigonometria_radianes":
            return rf"\theta = {datos.get('grados', '30')}^\circ \cdot \frac{{\pi}}{{180^\circ}}"
        return rf"\log_{{{datos.get('base', 'b')}}}({datos.get('argumento', 'x')})"
    return DEFAULT_FORMULA_LATEX


def _estado_inicial() -> dict[str, Any]:
    esquema_def = _archivo_mas_reciente(ESQUEMAS_HTML_DIR, (".html",), "tetraedro_cauchy.html")
    anim_def = _archivo_mas_reciente(ASSETS_VAULT_DIR, (".mp4", ".gif"), "teorema-3-1-tetraedro.mp4")
    return {
        "estado": "reposo",
        "mensaje": "Lista cuando tú quieras. Escríbeme aquí.",
        "origen": "inicial",
        "formula_latex": DEFAULT_FORMULA_LATEX,
        "tema_slug": None,
        "concepto_slug": None,
        "codigo_fuente": None,
        "codigo_lenguaje": "julia",
        "codigo_titulo": None,
        "codigo_error": None,
        "esquema_activo": esquema_def,
        "animacion_activa": anim_def,
        "vista_sugerida": "avatar",
        "volver_avatar_en": None,
        "pendientes_sm2": _contar_pendientes_sm2(),
        "total_notas_boveda": _contar_notas_boveda(),
        "timestamp": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def cargar_presencia(ruta: Path = PRESENCIA_JSON) -> dict[str, Any]:
    """Lee el JSON de presencia actual y resuelve retorno automático al rostro si expiró."""
    base = _estado_inicial()
    if not ruta.exists():
        return base
    try:
        data = json.loads(ruta.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            base.update(
                {
                    k: v
                    for k, v in data.items()
                    if v is not None
                    or k in ("tema_slug", "concepto_slug", "codigo_fuente", "codigo_titulo", "codigo_error", "volver_avatar_en")
                }
            )
    except Exception:
        return base
    if base.get("estado") not in ESTADOS_VALIDOS:
        base["estado"] = "reposo"
    if base.get("vista_sugerida") not in VISTAS_VALIDAS:
        base["vista_sugerida"] = "avatar"

    volver_en = base.get("volver_avatar_en")
    if volver_en and base.get("vista_sugerida") != "avatar":
        try:
            ahora = dt.datetime.now().astimezone()
            objetivo = dt.datetime.fromisoformat(str(volver_en))
            if objetivo.tzinfo is None:
                objetivo = objetivo.replace(tzinfo=ahora.tzinfo)
            if ahora >= objetivo:
                base["vista_sugerida"] = "avatar"
                base["estado"] = "reposo"
                base["volver_avatar_en"] = None
                base["timestamp"] = ahora.isoformat(timespec="seconds")
                _escribir_atomico(ruta, base)
        except Exception:
            base["volver_avatar_en"] = None

    base["pendientes_sm2"] = _contar_pendientes_sm2()
    base["total_notas_boveda"] = _contar_notas_boveda()
    return base


def actualizar_presencia(
    estado: str | None = None,
    mensaje: str | None = None,
    origen: str = "manual",
    formula_latex: str | None = None,
    tema_slug: str | None = None,
    concepto_slug: str | None = None,
    codigo_fuente: str | None = None,
    codigo_lenguaje: str | None = None,
    codigo_titulo: str | None = None,
    codigo_error: str | None = None,
    esquema_activo: str | None = None,
    animacion_activa: str | None = None,
    vista_sugerida: str | None = None,
    volver_avatar_segundos: float | None = None,
    ruta: Path = PRESENCIA_JSON,
) -> dict[str, Any]:
    """Fusiona cambios sobre el estado previo y escribe PRESENCIA_JSON de forma atómica."""
    actual = cargar_presencia(ruta=ruta)

    if estado is not None:
        if estado not in ESTADOS_VALIDOS:
            raise ValueError(f"Estado inválido '{estado}'. Opciones: {sorted(ESTADOS_VALIDOS)}")
        actual["estado"] = estado
        if estado != "pista" and codigo_error is None:
            actual["codigo_error"] = None
    if mensaje is not None:
        actual["mensaje"] = _embellecer_math_inline(mensaje)
    if origen:
        actual["origen"] = origen
    if formula_latex is not None:
        actual["formula_latex"] = formula_latex
    if tema_slug is not None:
        actual["tema_slug"] = tema_slug
    if concepto_slug is not None:
        actual["concepto_slug"] = concepto_slug
    if codigo_fuente is not None:
        actual["codigo_fuente"] = codigo_fuente
    if codigo_lenguaje is not None:
        actual["codigo_lenguaje"] = codigo_lenguaje
    if codigo_titulo is not None:
        actual["codigo_titulo"] = codigo_titulo
    if codigo_error is not None:
        actual["codigo_error"] = codigo_error
    if esquema_activo is not None:
        actual["esquema_activo"] = esquema_activo
    if animacion_activa is not None:
        actual["animacion_activa"] = animacion_activa
    if vista_sugerida is not None:
        if vista_sugerida not in VISTAS_VALIDAS:
            raise ValueError(f"Vista sugerida inválida '{vista_sugerida}'. Opciones: {sorted(VISTAS_VALIDAS)}")
        actual["vista_sugerida"] = vista_sugerida

    ahora = dt.datetime.now().astimezone()
    if volver_avatar_segundos is not None and volver_avatar_segundos > 0:
        actual["volver_avatar_en"] = (ahora + dt.timedelta(seconds=volver_avatar_segundos)).isoformat(timespec="seconds")
    else:
        actual["volver_avatar_en"] = None

    actual["pendientes_sm2"] = _contar_pendientes_sm2()
    actual["total_notas_boveda"] = _contar_notas_boveda()
    actual["timestamp"] = ahora.isoformat(timespec="seconds")

    _escribir_atomico(ruta, actual)
    return actual


def actualizar_presencia_segura(**kwargs: Any) -> None:
    """Actualiza la presencia sin propagar excepciones (no-op mientras Companion esté en pausa)."""
    if not companion_activo():
        return
    try:
        actualizar_presencia(**kwargs)
    except Exception:
        pass


def ejecutar_accion_sistema(accion: str, ruta: Path = PRESENCIA_JSON) -> dict[str, Any]:
    """Ejecuta una acción local en el PC cuando JADE lo determina y refleja el estado."""
    if accion == "open_obsidian":
        if not VAULT_ROOT.exists():
            return {"ok": False, "error": f"Bóveda no encontrada: {VAULT_ROOT}"}
        obsidian_uri = f"obsidian://open?path={urllib.parse.quote(str(VAULT_ROOT))}"
        try:
            os.startfile(obsidian_uri)  # type: ignore[attr-defined]
            metodo = "obsidian://open"
        except OSError:
            os.startfile(str(VAULT_ROOT))  # type: ignore[attr-defined]
            metodo = "explorer"
        pres = actualizar_presencia(
            estado="reposo",
            mensaje="Abriendo tu bóveda de JADE en Obsidian...",
            origen="jade_presencia.py",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "accion": accion, "metodo": metodo, "presencia": pres}

    if accion == "launch_jade_lab":
        lab_dir = APPS_DIR / "jade_lab"
        rel_exe = lab_dir / "target" / "release" / "jade_lab.exe"
        dbg_exe = lab_dir / "target" / "debug" / "jade_lab.exe"
        exe = rel_exe if rel_exe.exists() else (dbg_exe if dbg_exe.exists() else None)
        if exe is not None:
            subprocess.Popen([str(exe)], cwd=str(lab_dir))
            modo = exe.name
        else:
            subprocess.Popen(["cargo", "run"], cwd=str(lab_dir))
            modo = "cargo run"
        pres = actualizar_presencia(
            estado="pizarron",
            mensaje="JADE Lab (Rust) iniciado en tu escritorio.",
            origen="jade_presencia.py",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "accion": accion, "modo": modo, "presencia": pres}

    if accion == "start_julia_daemon":
        import run_julia

        if run_julia.daemon_activo():
            pres = actualizar_presencia(
                estado="reposo",
                mensaje="El demonio de Julia ya estaba activo en el puerto 3000.",
                origen="jade_presencia.py",
                vista_sugerida="avatar",
                ruta=ruta,
            )
            return {"ok": True, "accion": accion, "already_running": True, "presencia": pres}
        bat = WORKSPACE_ROOT / "iniciar_demonio_julia.bat"
        if not bat.exists():
            return {"ok": False, "error": f"No se encontró {bat}"}
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        subprocess.Popen(["cmd.exe", "/c", str(bat)], cwd=str(WORKSPACE_ROOT), creationflags=flags)
        pres = actualizar_presencia(
            estado="calculando",
            mensaje="Iniciando demonio de Julia en puerto 3000...",
            origen="jade_presencia.py",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "accion": accion, "already_running": False, "presencia": pres}

    if accion == "audit_vault":
        import indexar_boveda

        rep = indexar_boveda.auditar_boveda()
        if rep["ok"]:
            msg = f"Bóveda saludable ({rep['total_md']} notas, 0 enlaces rotos)."
            est = "reposo"
        else:
            msg = (
                f"Auditoría detectó incidencias: {len(rep['broken_links'])} enlaces rotos, "
                f"{len(rep['missing_yaml_fields'])} YAML incompletos."
            )
            est = "pista"
        pres = actualizar_presencia(
            estado=est,
            mensaje=msg,
            origen="indexar_boveda.py",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "accion": accion, "reporte": rep, "presencia": pres}

    raise ValueError(f"Acción no reconocida: {accion}")


def _resolver_archivo_dinamico(
    carpeta: Path,
    extensiones: tuple[str, ...],
    norm: str,
    fallback: str,
) -> str:
    """Busca dinámicamente el archivo más relevante por coincidencia de tokens en su nombre."""
    if not carpeta.exists():
        return fallback
    archivos = sorted(
        (p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in extensiones),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not archivos:
        return fallback

    stopwords = {"esquema", "interactivo", "video", "animacion", "mp4", "gif", "el", "la", "de", "del", "en", "un", "una", "muestrame", "abre", "ver"}
    tokens = [t for t in re.findall(r"[a-z0-9]+", norm) if len(t) >= 2 and t not in stopwords]
    if tokens:
        mejor: tuple[int, str] | None = None
        for p in archivos:
            stem_norm = _norm(p.stem).replace("_", " ").replace("-", " ")
            score = sum(3 if t in stem_norm.split() else (1 if t in stem_norm else 0) for t in tokens)
            if score > 0 and (mejor is None or score > mejor[0]):
                mejor = (score, p.name)
        if mejor is not None:
            return mejor[1]

    return archivos[0].name


def _resolver_esquema_por_texto(norm: str) -> str:
    return _resolver_archivo_dinamico(ESQUEMAS_HTML_DIR, (".html",), norm, "tetraedro_cauchy.html")


def _resolver_animacion_por_texto(norm: str) -> str:
    return _resolver_archivo_dinamico(ASSETS_VAULT_DIR, (".mp4", ".gif", ".png"), norm, "teorema-3-1-tetraedro.mp4")


def _resolver_calculo_sympy(texto: str, norm: str, ruta: Path) -> dict[str, Any] | None:
    op = None
    arg_raw = ""
    for prefijo in ("deriva ", "integra ", "simplifica ", "factoriza "):
        if norm.startswith(prefijo):
            op = prefijo.strip()
            arg_raw = texto.strip()[len(prefijo):].strip()
            break
    if op is None:
        return None

    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import (
            implicit_multiplication_application,
            parse_expr,
            standard_transformations,
        )

        x = sp.Symbol("x", real=True)
        transforms = standard_transformations + (implicit_multiplication_application,)
        expr = parse_expr(
            arg_raw.replace("^", "**"),
            local_dict={"x": x, "e": sp.E, "pi": sp.pi},
            transformations=transforms,
        )
        if op == "deriva":
            res = sp.simplify(sp.diff(expr, x))
            latex = rf"\frac{{d}}{{dx}}\left({sp.latex(expr)}\right) = {sp.latex(res)}"
        elif op == "integra":
            res = sp.integrate(expr, x)
            latex = rf"\int \left({sp.latex(expr)}\right)\,dx = {sp.latex(res)} + C"
        elif op == "simplifica":
            res = sp.simplify(expr)
            latex = rf"{sp.latex(expr)} = {sp.latex(res)}"
        else:
            res = sp.factor(expr)
            latex = rf"{sp.latex(expr)} = {sp.latex(res)}"

        pres = actualizar_presencia(
            estado="pizarron",
            mensaje=f"Resultado ({op}): ${sp.latex(res)}$",
            origen="chat_local",
            formula_latex=latex,
            vista_sugerida="formula",
            ruta=ruta,
        )
        return {"ok": True, "presencia": pres}
    except Exception:
        pres = actualizar_presencia(
            estado="pista",
            mensaje="No pude interpretar esa expresión. Prueba por ejemplo: deriva x^3 + 2x",
            origen="chat_local",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "presencia": pres}


def _extraer_formula_de_nota(ruta_rel: str | None) -> str | None:
    if not ruta_rel:
        return None
    try:
        p = (VAULT_ROOT / ruta_rel).resolve()
        p.relative_to(VAULT_ROOT.resolve())
        if not p.is_file():
            return None
        txt = p.read_text(encoding="utf-8", errors="replace")
        import re

        m = re.search(r"\$\$(.+?)\$\$", txt, flags=re.S) or re.search(r"\$([^$\n]{3,160})\$", txt)
        if m:
            return " ".join(m.group(1).split()).strip()
    except Exception:
        return None
    return None


def procesar_mensaje_chat(
    texto: str,
    ruta: Path = PRESENCIA_JSON,
    inbox_ruta: Path = INBOX_JSON,
) -> dict[str, Any]:
    """Interpreta instrucciones enviadas desde la hitbox de chat y decide qué mostrar o ejecutar."""
    limpio = texto.strip()
    if not limpio:
        return {"ok": False, "error": "Mensaje vacío."}

    _registrar_en_inbox(limpio, inbox_ruta=inbox_ruta)
    norm = _norm(limpio)

    # 1. Volver al rostro
    if any(k in norm for k in ("cara", "rostro", "oculta", "regresa", "vuelve al rostro")):
        pres = actualizar_presencia(
            estado="reposo",
            mensaje="Aquí estoy. ¿Qué revisamos ahora?",
            origen="chat_local",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "presencia": pres}

    # 2. Acciones en el PC decididas por JADE
    if "obsidian" in norm or "abre la boveda" in norm or "abrir boveda" in norm:
        return ejecutar_accion_sistema("open_obsidian", ruta=ruta)
    if any(k in norm for k in ("jade lab", "laboratorio", "simulador")):
        return ejecutar_accion_sistema("launch_jade_lab", ruta=ruta)
    if any(k in norm for k in ("demonio", "inicia julia", "arranca julia")):
        return ejecutar_accion_sistema("start_julia_daemon", ruta=ruta)
    if any(k in norm for k in ("audita", "auditoria")):
        return ejecutar_accion_sistema("audit_vault", ruta=ruta)

    # 3. Esquemas interactivos
    if any(k in norm for k in ("esquema", "interactivo", "3d")):
        esquema = _resolver_esquema_por_texto(norm)
        pres = actualizar_presencia(
            estado="pizarron",
            mensaje=f"Mostrando esquema interactivo: {esquema}",
            origen="chat_local",
            esquema_activo=esquema,
            vista_sugerida="esquema",
            ruta=ruta,
        )
        return {"ok": True, "presencia": pres}

    # 4. Animaciones / Videos
    if any(k in norm for k in ("video", "animacion", "mp4", "gif")):
        anim = _resolver_animacion_por_texto(norm)
        pres = actualizar_presencia(
            estado="pizarron",
            mensaje=f"Reproduciendo animación: {anim}",
            origen="chat_local",
            animacion_activa=anim,
            vista_sugerida="animacion",
            ruta=ruta,
        )
        return {"ok": True, "presencia": pres}

    # 5. Generar ejercicio parametrizado
    if any(k in norm for k in ("ejercicio", "reto", "practica")):
        import banco_ejercicios

        if "principales" in norm:
            tipo = "esfuerzos_principales"
        elif any(k in norm for k in ("desigualdad", "zill")):
            tipo = "desigualdades_zill"
        elif any(k in norm for k in ("precalculo", "diagnostico")):
            tipo = "diagnostico_precalculo"
        else:
            tipo = "tensor_cauchy"

        ej = banco_ejercicios.generar_ejercicio(tipo)
        TMP_DIR.mkdir(parents=True, exist_ok=True)
        out_path = TMP_DIR / "ejercicio_actual.json"
        out_path.write_text(json.dumps(ej, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        pres = actualizar_presencia(
            estado="pizarron",
            mensaje=ej["enunciado"],
            origen="chat_local",
            formula_latex=formula_para_ejercicio(ej),
            tema_slug=ej.get("tema_slug"),
            vista_sugerida="formula",
            ruta=ruta,
        )
        return {"ok": True, "ejercicio": ej, "archivo": str(out_path), "presencia": pres}

    # 6. Cálculo simbólico directo con SymPy
    sym_res = _resolver_calculo_sympy(limpio, norm, ruta=ruta)
    if sym_res is not None:
        return sym_res

    # 7. Repasos SM-2 pendientes
    if any(k in norm for k in ("pendiente", "repaso", "que toca")):
        import jade_state

        pendientes = jade_state.obtener_pendientes_repaso(jade_state.cargar_estado())
        if not pendientes:
            msg = "No tienes repasos SM-2 vencidos hoy. Podemos avanzar con nueva teoría."
        else:
            top_slugs = ", ".join(p["slug"] for p in pendientes[:3])
            extra = "..." if len(pendientes) > 3 else "."
            msg = f"Tienes {len(pendientes)} repasos vencidos: {top_slugs}{extra}"
        pres = actualizar_presencia(
            estado="reposo",
            mensaje=msg,
            origen="chat_local",
            vista_sugerida="avatar",
            ruta=ruta,
        )
        return {"ok": True, "pendientes": pendientes, "presencia": pres}

    # 8. Fórmulas clave y búsqueda RAG en bóveda
    for keywords, formula, desc, slug in _FORMULAS_CLAVE:
        if any(k in norm for k in keywords):
            pres = actualizar_presencia(
                estado="pizarron",
                mensaje=desc,
                origen="chat_local",
                formula_latex=formula,
                tema_slug=slug,
                vista_sugerida="formula",
                ruta=ruta,
            )
            return {"ok": True, "presencia": pres}

    import indexar_boveda

    hits = indexar_boveda.buscar_en_indice(limpio, limite=3)
    pide_formula = any(k in norm for k in ("formula", "ecuacion"))
    if hits:
        top = hits[0]
        extracto = " ".join(str(top.get("extracto") or "").split())[:115]
        if pide_formula or top.get("tipo") == "formula":
            formula_nota = _extraer_formula_de_nota(top.get("ruta"))
            pres = actualizar_presencia(
                estado="pizarron",
                mensaje=f"{top['slug']}: {extracto}",
                origen="chat_local",
                formula_latex=formula_nota,
                tema_slug=top["slug"],
                vista_sugerida="formula",
                ruta=ruta,
            )
        else:
            pres = actualizar_presencia(
                estado="reposo",
                mensaje=f"{top['slug']}: {extracto}",
                origen="chat_local",
                tema_slug=top["slug"],
                vista_sugerida="avatar",
                ruta=ruta,
            )
        return {"ok": True, "presencia": pres}

    if any(k in norm for k in ("hola", "buenos", "buenas", "hey")):
        msg = "¡Hola Yeltsin! Pídeme una fórmula, un esquema, un ejercicio o que derive algo."
    else:
        msg = "Mensaje guardado para Antigravity. Aquí puedo mostrarte fórmulas, esquemas o derivar expresiones."

    pres = actualizar_presencia(
        estado="reposo",
        mensaje=msg,
        origen="chat_local",
        vista_sugerida="avatar",
        ruta=ruta,
    )
    return {"ok": True, "presencia": pres}


def main() -> int:
    parser = argparse.ArgumentParser(description="Controla el estado visual de JADE Companion y acciones del PC.")
    parser.add_argument("--estado", choices=sorted(ESTADOS_VALIDOS), help="Estado emocional/técnico de JADE.")
    parser.add_argument("--mensaje", help="Mensaje corto mostrado debajo de la pantalla.")
    parser.add_argument("--origen", default="manual", help="Identificador del script u origen.")
    parser.add_argument("--formula", help="Expresión LaTeX a proyectar en lugar de su rostro.")
    parser.add_argument("--tema", help="Slug del tema activo.")
    parser.add_argument("--concepto", help="Slug de nota en Obsidian para abrir en la vista concepto.")
    parser.add_argument("--codigo", help="Bloque de código (o ruta a archivo) a proyectar en el escenario.")
    parser.add_argument("--lenguaje", default=None, help="Lenguaje del código proyectado (ej. julia, python, rust).")
    parser.add_argument("--codigo-titulo", default=None, help="Título corto del bloque de código.")
    parser.add_argument("--esquema", help="Archivo .html en esquemas_html/ a proyectar.")
    parser.add_argument("--animacion", help="Archivo .mp4/.gif/.png en Assets/ a proyectar.")
    parser.add_argument("--vista", choices=sorted(VISTAS_VALIDAS), help="Capa central a mostrar.")
    parser.add_argument(
        "--volver-avatar-segundos",
        type=float,
        default=None,
        help="Segundos tras los cuales la pantalla regresa sola al rostro.",
    )
    parser.add_argument("--ejecutar", choices=ACCIONES_VALIDAS, help="Ejecuta una acción local en el computador.")
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Permite proyectar presencia manualmente aunque JADE Companion esté en pausa temporal.",
    )
    args = parser.parse_args()

    if not companion_activo() and not args.forzar and not args.ejecutar:
        print(
            json.dumps(
                {
                    "ok": False,
                    "pausado": True,
                    "mensaje": "JADE Companion está en pausa temporal. Usa --forzar o JADE_COMPANION_ENABLED=1 para proyectar manualmente.",
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    resultado: dict[str, Any] = {}
    if args.ejecutar:
        resultado = ejecutar_accion_sistema(args.ejecutar)

    codigo_fuente = args.codigo
    codigo_titulo = args.codigo_titulo
    codigo_lenguaje = args.lenguaje
    if codigo_fuente is not None:
        cand_path = Path(codigo_fuente)
        if cand_path.is_file():
            codigo_titulo = codigo_titulo or cand_path.name
            if not codigo_lenguaje:
                ext_map = {".jl": "julia", ".py": "python", ".rs": "rust", ".js": "javascript", ".html": "html"}
                codigo_lenguaje = ext_map.get(cand_path.suffix.lower(), "text")
            codigo_fuente = cand_path.read_text(encoding="utf-8", errors="replace")

    tiene_cambios_visuales = any(
        x is not None
        for x in (
            args.estado,
            args.mensaje,
            args.formula,
            args.tema,
            args.concepto,
            codigo_fuente,
            args.esquema,
            args.animacion,
            args.vista,
            args.volver_avatar_segundos,
        )
    )
    if tiene_cambios_visuales or not args.ejecutar:
        vista = args.vista
        if vista is None:
            if codigo_fuente is not None:
                vista = "codigo"
            elif args.concepto is not None:
                vista = "concepto"
            elif args.formula is not None:
                vista = "formula"
            elif args.esquema is not None:
                vista = "esquema"
            elif args.animacion is not None:
                vista = "animacion"
            else:
                vista = "avatar"

        pres = actualizar_presencia(
            estado=args.estado,
            mensaje=args.mensaje,
            origen=args.origen,
            formula_latex=args.formula,
            tema_slug=args.tema or args.concepto,
            concepto_slug=args.concepto,
            codigo_fuente=codigo_fuente,
            codigo_lenguaje=codigo_lenguaje,
            codigo_titulo=codigo_titulo,
            esquema_activo=args.esquema,
            animacion_activa=args.animacion,
            vista_sugerida=vista,
            volver_avatar_segundos=args.volver_avatar_segundos,
        )
        resultado = {**resultado, **pres} if resultado else pres

    print(json.dumps(resultado, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
