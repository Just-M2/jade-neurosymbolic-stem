"""Verificador determinista simbólico/numérico de respuestas con diagnóstico de errores."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import implicit_multiplication_application, parse_expr, standard_transformations

from jade_config import STATE_LOCK_FILE, asegurar_utf8_stdio
from jade_presencia import actualizar_presencia_segura
from jade_state import cargar_estado, guardar_estado, registrar_evaluacion, sincronizar_desde_boveda, sincronizar_obsidian
from yaml_utils import bloqueo_archivo

_TRANSFORMS = standard_transformations + (implicit_multiplication_application,)

# Tabla determinista de dimensiones y factores hacia SI para análisis dimensional de ingeniería
_TABLA_UNIDADES_SI: dict[str, tuple[str, float]] = {
    "pa": ("esfuerzo", 1.0),
    "n/m2": ("esfuerzo", 1.0),
    "n/m^2": ("esfuerzo", 1.0),
    "kpa": ("esfuerzo", 1e3),
    "kn/m2": ("esfuerzo", 1e3),
    "kn/m^2": ("esfuerzo", 1e3),
    "mpa": ("esfuerzo", 1e6),
    "n/mm2": ("esfuerzo", 1e6),
    "n/mm^2": ("esfuerzo", 1e6),
    "gpa": ("esfuerzo", 1e9),
    "kgf/cm2": ("esfuerzo", 98066.5),
    "kgf/cm^2": ("esfuerzo", 98066.5),
    "kgf/m2": ("esfuerzo", 9.80665),
    "psi": ("esfuerzo", 6894.75729),
    "bar": ("esfuerzo", 1e5),
    "n": ("fuerza", 1.0),
    "kn": ("fuerza", 1e3),
    "mn": ("fuerza", 1e6),
    "kgf": ("fuerza", 9.80665),
    "tonf": ("fuerza", 9806.65),
    "n*m": ("momento", 1.0),
    "kn*m": ("momento", 1e3),
    "kgf*m": ("momento", 9.80665),
    "tonf*m": ("momento", 9806.65),
    "m": ("longitud", 1.0),
    "cm": ("longitud", 1e-2),
    "mm": ("longitud", 1e-3),
    "rad": ("angulo", 1.0),
    "deg": ("angulo", math.pi / 180.0),
    "°": ("angulo", math.pi / 180.0),
}


def convertir_unidad_fisica(valor: float, unidad_origen: str, unidad_destino: str) -> tuple[bool, float | None, str]:
    """Convierte un valor entre unidades compatibles y devuelve (compatible, valor_convertido, explicacion)."""
    u_orig = unidad_origen.strip().lower().replace(" ", "")
    u_dest = unidad_destino.strip().lower().replace(" ", "")
    if u_orig == u_dest:
        return True, valor, "Misma unidad."
    info_o = _TABLA_UNIDADES_SI.get(u_orig)
    info_d = _TABLA_UNIDADES_SI.get(u_dest)
    if not info_o or not info_d:
        return False, None, f"Unidad no registrada para conversión ({unidad_origen} -> {unidad_destino})."
    if info_o[0] != info_d[0]:
        return (
            False,
            None,
            f"Incompatibilidad dimensional: '{unidad_origen}' es {info_o[0]} pero se esperaba '{unidad_destino}' ({info_d[0]}).",
        )
    factor = info_o[1] / info_d[1]
    return True, valor * factor, f"1 {unidad_origen} = {factor:g} {unidad_destino}"


def _extraer_numeros_y_unidad(raw: str) -> tuple[list[float], str | None]:
    unidad = None
    m_unit = re.search(r"\b(MPa|kPa|GPa|Pa|N|kN|rad|deg|°)\b", raw, flags=re.IGNORECASE)
    if m_unit:
        unidad = m_unit.group(1)
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw)]
    return nums, unidad


def _parsear_intervalo_usuario(raw: str) -> sp.Set:
    """Convierte texto tipo '[-2, 3]' o '(-oo, -1) U (2, oo)' en un Set de SymPy."""
    cleaned = raw.strip().replace("∞", "oo").replace("inf", "oo")
    partes = [p.strip() for p in re.split(r"\s*(?:\bU\b|\bunion\b|∪)\s*", cleaned) if p.strip()]
    sets: list[sp.Set] = []
    for p in partes:
        m = re.fullmatch(r"([\[\(])\s*([^,]+)\s*,\s*([^\]\)]+)\s*([\]\)])", p)
        if not m:
            raise ValueError(f"Intervalo no reconocido: '{p}'")
        left_open = m.group(1) == "("
        right_open = m.group(4) == ")"
        a = parse_expr(m.group(2).replace("^", "**"), transformations=_TRANSFORMS)
        b = parse_expr(m.group(3).replace("^", "**"), transformations=_TRANSFORMS)
        sets.append(sp.Interval(a, b, left_open=left_open, right_open=right_open))
    res = sets[0]
    for s in sets[1:]:
        res = sp.Union(res, s)
    return res


def verificar_tensor_cauchy(ej: dict[str, Any], respuesta: dict[str, Any], tol: float = 0.02) -> dict[str, Any]:
    S = np.array(ej["datos"]["S"], dtype=float)
    v = np.array(ej["datos"]["v_no_unitario"], dtype=float)
    u = np.array(ej["datos"]["u"], dtype=float)
    su_real = np.array(ej["solucion"]["su"], dtype=float)
    sn_real = float(ej["solucion"]["sn"])
    st_real = float(ej["solucion"]["st_mag"])

    su_user = np.array(respuesta["su"], dtype=float)
    sn_user = float(respuesta.get("sn", sn_real))
    st_user = float(respuesta.get("st_mag", st_real))
    unidad_user = respuesta.get("unidad")

    if unidad_user and unidad_user.lower() != "mpa":
        comp, sn_conv, detalle_conv = convertir_unidad_fisica(sn_user, unidad_user, "MPa")
        equiv = bool(comp and sn_conv is not None and math.isclose(sn_conv, sn_real, abs_tol=tol, rel_tol=0.015))
        pista_u = (
            f"El valor físico en {unidad_user} es equivalente ({detalle_conv}), pero debes expresarlo en MPa."
            if equiv
            else f"Revisa las unidades entregadas ({unidad_user}): el tensor de entrada está en MPa ({detalle_conv})."
        )
        return {
            "correcto": False,
            "codigo_error": "ERROR_UNIDADES",
            "equivalente_fisico": equiv,
            "pista": pista_u,
        }

    ok_su = np.allclose(su_user, su_real, atol=tol, rtol=0.01)
    ok_sn = math.isclose(sn_user, sn_real, abs_tol=tol, rel_tol=0.01)
    ok_st = math.isclose(st_user, st_real, abs_tol=tol, rel_tol=0.01)

    if ok_su and ok_sn and ok_st:
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Cálculo vectorial y proyecciones exactas."}

    if np.allclose(su_user, -su_real, atol=tol, rtol=0.01) or math.isclose(sn_user, -sn_real, abs_tol=tol):
        return {
            "correcto": False,
            "codigo_error": "ERROR_SIGNO",
            "pista": "Las magnitudes coinciden pero el signo está invertido: revisa la orientación de u o la convención de tensión (+).",
        }

    if np.allclose(su_user, S @ v, atol=0.1, rtol=0.02):
        return {
            "correcto": False,
            "codigo_error": "ERROR_NORMALIZACION_U",
            "pista": "Multiplicaste S por el vector v sin normalizarlo: recuerda dividir v entre ||v|| antes de aplicar Cauchy.",
        }

    if np.allclose(su_user, S.T @ u, atol=tol, rtol=0.01) and not np.allclose(S, S.T):
        return {
            "correcto": False,
            "codigo_error": "ERROR_CONVENCION_TRANSPUESTA",
            "pista": "Aplicaste la transpuesta S^T (errata de Castillo p. 10) en lugar de la ec. (4.7) donde el 1er índice es columna.",
        }

    if not ok_su:
        return {
            "correcto": False,
            "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
            "pista": "El vector esfuerzo s_u no coincide con el producto matriz-vector {s_u} = (s){u}. Revisa cada componente.",
        }
    return {
        "correcto": False,
        "codigo_error": "ERROR_PROYECCION_NORMAL_CORTANTE",
        "pista": "El vector s_u es correcto, pero falla la descomposición s_n = s_u · u o ||s_t|| = ||s_u - s_n u||.",
    }


def verificar_esfuerzos_principales(ej: dict[str, Any], respuesta: dict[str, Any], tol: float = 0.05) -> dict[str, Any]:
    p_real = sorted([float(x) for x in ej["solucion"]["principales"]], reverse=True)
    p_user = sorted([float(x) for x in respuesta["principales"]], reverse=True)
    if len(p_user) != 3:
        return {
            "correcto": False,
            "codigo_error": "ERROR_DIMENSION",
            "pista": "Se esperan exactamente 3 esfuerzos principales (σ1, σ2, σ3).",
        }
    if all(math.isclose(a, b, abs_tol=tol, rel_tol=0.01) for a, b in zip(p_user, p_real)):
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Invariantes y raíces principales correctas."}
    if all(math.isclose(-a, b, abs_tol=tol, rel_tol=0.01) for a, b in zip(sorted(p_user), p_real)):
        return {
            "correcto": False,
            "codigo_error": "ERROR_SIGNO",
            "pista": "Las magnitudes coinciden pero los signos de las raíces cúbicas están invertidos (revisa -s_u^3 + I1 s_u^2 - I2 s_u + I3 = 0).",
        }
    return {
        "correcto": False,
        "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
        "pista": "Las raíces no satisfacen det(S - σI) = 0. Verifica primero I1 = tr(S) e I3 = det(S).",
    }


def verificar_desigualdad_zill(ej: dict[str, Any], respuesta: dict[str, Any]) -> dict[str, Any]:
    target = sp.sympify(ej["solucion"]["sympy_srepr"])
    raw_interval = str(respuesta.get("intervalo", "")).strip()
    try:
        user_set = _parsear_intervalo_usuario(raw_interval)
    except ValueError as exc:
        return {"correcto": False, "codigo_error": "ERROR_FORMATO_INTERVALO", "pista": str(exc)}

    if user_set == target:
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Conjunto solución exacto."}
    if sp.Complement(sp.S.Reals, user_set) == target:
        return {
            "correcto": False,
            "codigo_error": "ERROR_SIGNO",
            "pista": "Obtuviste exactamente el intervalo complementario: invertiste el sentido de la desigualdad.",
        }
    if getattr(user_set, "closure", None) == getattr(target, "closure", None):
        return {
            "correcto": False,
            "codigo_error": "ERROR_EXTREMOS_ABIERTOS_CERRADOS",
            "pista": "Los puntos críticos son correctos, pero revisa si los extremos llevan paréntesis ( ) o corchetes [ ].",
        }
    return {
        "correcto": False,
        "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
        "pista": "Los puntos críticos o intervalos no satisfacen la desigualdad original; prueba un valor de prueba en cada subintervalo.",
    }


def verificar_diagnostico(ej: dict[str, Any], respuesta: dict[str, Any], tol: float = 1e-3) -> dict[str, Any]:
    raw_val = str(respuesta.get("valor", "")).strip()
    exact_target = parse_expr(ej["solucion"]["valor_exacto"], transformations=_TRANSFORMS)
    try:
        cleaned = raw_val.replace("^", "**").replace("°", "")
        user_expr = parse_expr(cleaned, transformations=_TRANSFORMS)
    except Exception as exc:
        return {"correcto": False, "codigo_error": "ERROR_FORMATO", "pista": f"No se pudo interpretar '{raw_val}': {exc}"}

    diff = sp.simplify(user_expr - exact_target)
    if diff == 0 or abs(complex(user_expr.evalf()) - complex(exact_target.evalf())) <= tol:
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Respuesta exacta."}
    if sp.simplify(user_expr + exact_target) == 0:
        return {"correcto": False, "codigo_error": "ERROR_SIGNO", "pista": "Falta o sobra un signo negativo."}
    return {
        "correcto": False,
        "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
        "pista": "El valor no coincide con el resultado esperado. Revisa la definición o regla aplicada.",
    }


def verificar_circulo_mohr_2d(ej: dict[str, Any], respuesta: dict[str, Any], tol: float = 0.05) -> dict[str, Any]:
    sol = ej["solucion"]
    datos = ej.get("datos", {})
    sx = float(datos.get("sigma_x", 0.0))
    sy = float(datos.get("sigma_y", 0.0))
    txy = float(datos.get("tau_xy", 0.0))

    sprom_real = float(sol["sigma_prom"])
    tmax_real = float(sol["tau_max"])
    s1_real = float(sol["sigma_1"])
    s2_real = float(sol["sigma_2"])

    unidad_user = respuesta.get("unidad")
    if unidad_user and unidad_user.lower() != "mpa":
        return {
            "correcto": False,
            "codigo_error": "ERROR_UNIDADES",
            "pista": f"Se esperan esfuerzos en MPa (recibido: {unidad_user}).",
        }

    sprom_u = float(respuesta.get("sigma_prom", sprom_real))
    tmax_u = float(respuesta.get("tau_max", tmax_real))
    s1_u = float(respuesta.get("sigma_1", s1_real))
    s2_u = float(respuesta.get("sigma_2", s2_real))

    ok_prom = math.isclose(sprom_u, sprom_real, abs_tol=tol, rel_tol=0.01)
    ok_tmax = math.isclose(tmax_u, tmax_real, abs_tol=tol, rel_tol=0.01)
    ok_s1 = math.isclose(s1_u, s1_real, abs_tol=tol, rel_tol=0.01)
    ok_s2 = math.isclose(s2_u, s2_real, abs_tol=tol, rel_tol=0.01)

    if ok_prom and ok_tmax and ok_s1 and ok_s2:
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Centro, radio R = τ_max y esfuerzos principales exactos."}

    # Trampa clásica: olvidar dividir (σx - σy) entre 2 al calcular el radio R
    r_sin_div2 = math.hypot(sx - sy, txy)
    if math.isclose(tmax_u, r_sin_div2, abs_tol=0.1, rel_tol=0.02):
        return {
            "correcto": False,
            "codigo_error": "ERROR_RADIO_SIN_MITAD",
            "pista": "Al calcular el radio R olvidaste dividir (σx - σy) entre 2 dentro de la raíz: R = sqrt(((σx - σy)/2)^2 + τxy^2).",
        }

    if math.isclose(sprom_u, (sx - sy) / 2.0, abs_tol=tol) and not ok_prom:
        return {
            "correcto": False,
            "codigo_error": "ERROR_SIGNO_CENTRO",
            "pista": "Restaste (σx - σy)/2 en lugar de promediar (σx + σy)/2 para hallar el centro del círculo.",
        }

    if math.isclose(s1_u, s2_real, abs_tol=tol) and math.isclose(s2_u, s1_real, abs_tol=tol):
        return {
            "correcto": False,
            "codigo_error": "ERROR_ORDEN_PRINCIPALES",
            "pista": "Invertiste el orden de σ1 y σ2: por convención σ1 >= σ2.",
        }

    return {
        "correcto": False,
        "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
        "pista": "Verifica primero el centro σ_prom = (σx + σy)/2 y el radio R = sqrt(((σx - σy)/2)^2 + τxy^2).",
    }


def verificar_viga_isostatica(ej: dict[str, Any], respuesta: dict[str, Any], tol: float = 0.05) -> dict[str, Any]:
    sol = ej["solucion"]
    datos = ej.get("datos", {})
    L = float(datos.get("L", 1.0))
    w = float(datos.get("w", 0.0))
    P = float(datos.get("P", 0.0))

    ra_real = float(sol["R_A"])
    vmax_real = float(sol["V_max"])
    mmax_real = float(sol["M_max"])

    ra_u = float(respuesta.get("R_A", ra_real))
    vmax_u = float(respuesta.get("V_max", vmax_real))
    mmax_u = float(respuesta.get("M_max", mmax_real))

    ok_ra = math.isclose(ra_u, ra_real, abs_tol=tol, rel_tol=0.01)
    ok_v = math.isclose(vmax_u, vmax_real, abs_tol=tol, rel_tol=0.01)
    ok_m = math.isclose(mmax_u, mmax_real, abs_tol=tol, rel_tol=0.01)

    if ok_ra and ok_v and ok_m:
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Equilibrio estático, cortante y momento máximo exactos."}

    # Trampa de usar wL^2/12 (empotrada) o wL^2/2 (voladizo) en vez de wL^2/8
    if w > 0 and (
        math.isclose(mmax_u, (w * L**2) / 12.0 + (P * L) / 4.0, abs_tol=0.1)
        or math.isclose(mmax_u, (w * L**2) / 2.0 + (P * L) / 4.0, abs_tol=0.1)
    ):
        return {
            "correcto": False,
            "codigo_error": "ERROR_FORMULA_MOMENTO_APOYOS",
            "pista": "Las reacciones son correctas, pero usaste un denominador de empotramiento/voladizo: en viga simplemente apoyada el momento central por carga uniforme es w*L^2 / 8.",
        }

    if not ok_ra:
        return {
            "correcto": False,
            "codigo_error": "ERROR_EQUILIBRIO_REACCIONES",
            "pista": "La reacción R_A no cumple ΣFy = 0 por simetría: recuerda sumar w*L/2 + P/2.",
        }

    return {
        "correcto": False,
        "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
        "pista": "Revisa el área bajo el diagrama de cortante entre x = 0 y x = L/2 para obtener M_max.",
    }


def verificar_universal_simbolico(ej: dict[str, Any], respuesta: dict[str, Any], tol: float = 1e-3) -> dict[str, Any]:
    """Verificador universal declarativo con SymPy + análisis dimensional para cualquier fórmula o problema."""
    sol = ej["solucion"]
    target_str = str(sol.get("expresion") or sol.get("valor_exacto") or "").strip()
    unidad_esperada = str(sol.get("unidad") or ej.get("unidades") or "").strip()

    raw_val = str(respuesta.get("expresion") if "expresion" in respuesta else respuesta.get("valor", "")).strip()
    unidad_user = str(respuesta.get("unidad") or "").strip()

    local_dict: dict[str, Any] = {
        "e": sp.E,
        "pi": sp.pi,
        "sen": sp.sin,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "ln": sp.log,
        "log": sp.log,
        "sqrt": sp.sqrt,
    }
    for var_name in ("x", "y", "z", "t", "L", "w", "P", "E", "I", "A", "M", "V", "N", "R", "sigma", "tau", "theta"):
        local_dict[var_name] = sp.Symbol(var_name, real=True)

    try:
        target_expr = parse_expr(target_str.replace("^", "**"), local_dict=local_dict, transformations=_TRANSFORMS)
        user_expr = parse_expr(raw_val.replace("^", "**"), local_dict=local_dict, transformations=_TRANSFORMS)
    except Exception as exc:
        return {"correcto": False, "codigo_error": "ERROR_FORMATO", "pista": f"Expresión inválida '{raw_val}': {exc}"}

    # 1. Validar unidades si el ejercicio exige una unidad física específica
    if unidad_esperada and unidad_esperada.lower() not in ("adimensional", "ninguna", "") and unidad_user:
        if unidad_user.lower().replace(" ", "") != unidad_esperada.lower().replace(" ", ""):
            if not target_expr.free_symbols and not user_expr.free_symbols:
                comp, conv_val, det = convertir_unidad_fisica(float(user_expr.evalf()), unidad_user, unidad_esperada)
                equiv = bool(comp and conv_val is not None and math.isclose(conv_val, float(target_expr.evalf()), rel_tol=1e-2, abs_tol=tol))
                pista = (
                    f"Magnitud física equivalente ({det}), pero convierte el resultado a {unidad_esperada}."
                    if equiv
                    else f"Unidad incorrecta ({unidad_user}); se esperaba {unidad_esperada} ({det})."
                )
                return {"correcto": False, "codigo_error": "ERROR_UNIDADES", "equivalente_fisico": equiv, "pista": pista}
            return {
                "correcto": False,
                "codigo_error": "ERROR_UNIDADES",
                "pista": f"Se esperaba la unidad '{unidad_esperada}', pero indicaste '{unidad_user}'.",
            }

    # 2. Equivalencia simbólica o numérica exacta
    diff = sp.simplify(sp.expand(user_expr - target_expr))
    es_exacto = bool(diff == 0)
    if not es_exacto and not target_expr.free_symbols and not user_expr.free_symbols:
        es_exacto = abs(complex(user_expr.evalf()) - complex(target_expr.evalf())) <= tol
    if es_exacto:
        return {"correcto": True, "codigo_error": "CORRECTO", "pista": "Expresión y magnitud exactas."}

    # 3. Trampas declarativas personalizadas del ejercicio
    for codigo_trampa, info_trampa in (sol.get("trampas") or {}).items():
        trampa_str = info_trampa["expresion"] if isinstance(info_trampa, dict) else str(info_trampa)
        pista_trampa = (
            info_trampa.get("pista", f"Caíste en la trampa conocida {codigo_trampa}.")
            if isinstance(info_trampa, dict)
            else f"Detectado patrón de error {codigo_trampa}."
        )
        try:
            trampa_expr = parse_expr(trampa_str.replace("^", "**"), local_dict=local_dict, transformations=_TRANSFORMS)
            if sp.simplify(sp.expand(user_expr - trampa_expr)) == 0:
                return {"correcto": False, "codigo_error": codigo_trampa, "pista": pista_trampa}
        except Exception:
            continue

    # 4. Diagnóstico automático de signo y factor de escala (x2, /2, x1000, /1000)
    if sp.simplify(sp.expand(user_expr + target_expr)) == 0:
        return {"correcto": False, "codigo_error": "ERROR_SIGNO", "pista": "La expresión tiene el signo invertido."}

    if target_expr != 0:
        ratio = sp.simplify(user_expr / target_expr)
        if not ratio.free_symbols:
            r_val = float(ratio.evalf())
            if any(math.isclose(r_val, f, rel_tol=1e-3) for f in (2.0, 0.5, 10.0, 0.1, 1000.0, 1e-3, 1e6, 1e-6)):
                return {
                    "correcto": False,
                    "codigo_error": "ERROR_ESCALA_O_FACTOR",
                    "pista": f"Tu resultado difiere por un factor constante de {r_val:g} respecto al valor esperado.",
                }

    return {
        "correcto": False,
        "codigo_error": "ERROR_ALGEBRAICO_O_NUMERICO",
        "pista": "La expresión no es equivalente a la solución esperada. Revisa el planteamiento algebraico.",
    }


def verificar(ej: dict[str, Any], respuesta: dict[str, Any]) -> dict[str, Any]:
    tipo = ej["tipo"]
    if tipo == "tensor_cauchy":
        res = verificar_tensor_cauchy(ej, respuesta)
    elif tipo == "esfuerzos_principales":
        res = verificar_esfuerzos_principales(ej, respuesta)
    elif tipo == "desigualdades_zill":
        res = verificar_desigualdad_zill(ej, respuesta)
    elif tipo == "diagnostico_precalculo":
        res = verificar_diagnostico(ej, respuesta)
    elif tipo == "circulo_mohr_2d":
        res = verificar_circulo_mohr_2d(ej, respuesta)
    elif tipo == "viga_isostatica":
        res = verificar_viga_isostatica(ej, respuesta)
    elif tipo == "universal_simbolico":
        res = verificar_universal_simbolico(ej, respuesta)
    else:
        raise ValueError(f"Tipo de ejercicio no soportado: {tipo}")

    if res["correcto"]:
        actualizar_presencia_segura(
            estado="celebrando",
            mensaje=f"¡Correcto! {res['pista']}",
            origen="verificar_respuesta.py",
            tema_slug=ej.get("tema_slug"),
            codigo_error="CORRECTO",
        )
    else:
        actualizar_presencia_segura(
            estado="pista",
            mensaje=f"{res['codigo_error']}: {res['pista']}",
            origen="verificar_respuesta.py",
            tema_slug=ej.get("tema_slug"),
            codigo_error=res["codigo_error"],
        )
    return res


def main() -> int:
    asegurar_utf8_stdio()
    parser = argparse.ArgumentParser(description="Verifica respuestas de ejercicios JADE con diagnóstico de errores.")
    parser.add_argument("--ejercicio", required=True, help="Ruta al JSON generado por banco_ejercicios.py.")
    parser.add_argument("--respuesta", required=True, help="JSON inline o ruta a archivo JSON con la respuesta.")
    parser.add_argument("--registrar", action="store_true", help="Compatibilidad: el registro ya es automático por defecto.")
    parser.add_argument("--sin-registrar", action="store_true", help="Evalúa en seco sin persistir cambios en SM-2 ni en Obsidian.")
    args = parser.parse_args()

    ej = json.loads(Path(args.ejercicio).read_text(encoding="utf-8"))
    resp_path = Path(args.respuesta)
    resp = json.loads(resp_path.read_text(encoding="utf-8")) if resp_path.exists() else json.loads(args.respuesta)

    diag = verificar(ej, resp)
    debe_registrar = (not args.sin_registrar) and bool(ej.get("tema_slug"))
    if debe_registrar:
        with bloqueo_archivo(STATE_LOCK_FILE):
            estado = cargar_estado()
            sincronizar_desde_boveda(estado)
            calidad = 5 if diag["correcto"] else 1
            err_t = None if diag["correcto"] else diag["codigo_error"]
            err_d = None if diag["correcto"] else diag["pista"]
            res_reg = registrar_evaluacion(estado, ej["tema_slug"], calidad=calidad, error_tipo=err_t, error_detalle=err_d)
            guardar_estado(estado)
            sincronizar_obsidian(estado)
            diag["sm2_actualizado"] = {
                "slug": ej["tema_slug"],
                "nivel_dominio": res_reg["nivel_dominio"],
                "proximo_repaso": res_reg["proximo_repaso"],
                "credito_implicito_propagado": res_reg.get("credito_implicito_propagado", []),
            }
            try:
                import indexar_boveda

                indexar_boveda.sincronizar_artefactos_boveda()
            except Exception:
                pass

    print(json.dumps(diag, ensure_ascii=False, indent=2))
    return 0 if diag["correcto"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
