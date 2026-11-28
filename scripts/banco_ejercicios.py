"""Generador determinista de ejercicios parametrizados para Cálculo y Resistencia de Materiales."""

from __future__ import annotations

import argparse
import json
import math
import random
from typing import Any

import numpy as np
import sympy as sp

# Tripletas pitagóricas y enteros para vectores unitarios exactos o limpios
_DIRECCIONES_LIMPIAS = [
    ([1, 2, 2], 3),
    ([2, 3, 6], 7),
    ([1, 4, 8], 9),
    ([3, 4, 0], 5),
    ([4, 4, 7], 9),
]

# Matrices ortogonales racionales (Q * Q^T = I) para construir tensores simétricos con eigenvalores enteros
_BASES_ORTOGONALES = [
    np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]], dtype=float) / 3.0,
    np.array([[2, -2, 1], [1, 2, 2], [2, 1, -2]], dtype=float) / 3.0,
    np.array([[6, 3, -2], [-2, 6, 3], [3, -2, 6]], dtype=float) / 7.0,
]


def generar_tensor_cauchy(rng: random.Random) -> dict[str, Any]:
    """Genera un tensor de esfuerzo (simétrico o asimétrico didáctico) y un plano normal limpio."""
    s11 = rng.choice([20, 30, 40, 50, -25])
    s22 = rng.choice([15, 25, 35, -10])
    s33 = rng.choice([10, 30, 45])
    s12 = rng.choice([6, -6, 12, -12, 15])
    s13 = rng.choice([0, 9, -9, 12])
    s23 = rng.choice([0, 6, -6, 12])

    S = np.array([[s11, s12, s13], [s12, s22, s23], [s13, s23, s33]], dtype=float)
    vec_raw, norm_int = rng.choice(_DIRECCIONES_LIMPIAS)
    signos = [rng.choice([-1, 1]) if c != 0 else 1 for c in vec_raw]
    v = np.array([c * s for c, s in zip(vec_raw, signos)], dtype=float)
    u = v / norm_int

    su = S @ u
    sn = float(np.dot(su, u))
    st_vec = su - sn * u
    st_mag = float(np.linalg.norm(st_vec))

    return {
        "tipo": "tensor_cauchy",
        "tema_slug": "Formula-Tensor-Esfuerzo-Cauchy",
        "enunciado": (
            f"En un punto P el tensor de esfuerzo (en MPa) es S = {S.astype(int).tolist()}. "
            f"Para el plano con normal paralela al vector v = {v.astype(int).tolist()}, "
            "calcula el vector esfuerzo s_u, la magnitud normal s_n y la magnitud cortante ||s_t|| en MPa."
        ),
        "unidades": "MPa",
        "datos": {
            "S": S.tolist(),
            "v_no_unitario": v.tolist(),
            "norma_v": norm_int,
            "u": u.tolist(),
        },
        "solucion": {
            "su": [round(float(x), 6) for x in su],
            "sn": round(sn, 6),
            "st_vec": [round(float(x), 6) for x in st_vec],
            "st_mag": round(st_mag, 6),
        },
    }


def generar_esfuerzos_principales(rng: random.Random) -> dict[str, Any]:
    """Construye S = Q * diag(L1, L2, L3) * Q^T con eigenvalores enteros exactos."""
    Q = rng.choice(_BASES_ORTOGONALES)
    # Escala común (9 o 49) para que todas las entradas de S sean enteras
    denom_sq = 49 if abs(abs(Q[0, 0]) - 6 / 7) < 1e-6 else 9
    k1 = rng.randint(-4, 6)
    k2 = rng.randint(-2, 5)
    k3 = rng.randint(1, 7)
    vals = sorted([denom_sq * k1, denom_sq * k2, denom_sq * k3], reverse=True)
    if len(set(vals)) < 3:
        vals = [vals[0] + denom_sq, vals[1], vals[2] - denom_sq]

    D = np.diag(vals)
    S = np.rint(Q @ D @ Q.T).astype(int)
    I1 = int(np.trace(S))
    I2 = int(
        S[0, 0] * S[1, 1]
        + S[1, 1] * S[2, 2]
        + S[2, 2] * S[0, 0]
        - S[0, 1] ** 2
        - S[1, 2] ** 2
        - S[0, 2] ** 2
    )
    I3 = int(round(float(np.linalg.det(S))))

    return {
        "tipo": "esfuerzos_principales",
        "tema_slug": "Formula-Esfuerzos-Principales",
        "enunciado": (
            f"Dado el tensor simétrico de esfuerzo S = {S.tolist()} (MPa), "
            "determina los invariantes (I1, I2, I3) y los esfuerzos principales ordenados σ1 >= σ2 >= σ3 en MPa."
        ),
        "unidades": "MPa",
        "datos": {"S": S.tolist()},
        "solucion": {
            "invariantes": [I1, I2, I3],
            "principales": [int(v) for v in vals],
        },
    }


def generar_desigualdad_zill(rng: random.Random) -> dict[str, Any]:
    """Genera desigualdades de Unidad 1 (lineal con valor absoluto o cuadrática) resueltas con SymPy."""
    x = sp.Symbol("x", real=True)
    subtipo = rng.choice(["valor_absoluto", "cuadratica"])

    if subtipo == "valor_absoluto":
        a = rng.choice([2, 3, 4])
        b = rng.choice([-5, -3, -1, 1, 3, 5])
        c = rng.choice([3, 5, 7, 9])
        op = rng.choice(["<=", ">"])
        expr = sp.Abs(a * x + b) <= c if op == "<=" else sp.Abs(a * x + b) > c
        sol_set = sp.solveset(expr, x, domain=sp.S.Reals)
        enunciado_expr = f"|{a}x {'+' if b >= 0 else '-'} {abs(b)}| {op} {c}"
    else:
        r1, r2 = sorted(rng.sample(range(-5, 6), 2))
        op = rng.choice(["<=", ">"])
        poly = sp.expand((x - r1) * (x - r2))
        expr = poly <= 0 if op == "<=" else poly > 0
        sol_set = sp.solveset(expr, x, domain=sp.S.Reals)
        enunciado_expr = f"{sp.sstr(poly)} {op} 0"

    return {
        "tipo": "desigualdades_zill",
        "tema_slug": "Que-es-el-Calculo",
        "subtipo": subtipo,
        "enunciado": f"Resuelve la desigualdad en los números reales y expresa el conjunto solución en intervalos: {enunciado_expr}",
        "unidades": "adimensional",
        "datos": {"expresion": enunciado_expr, "sympy_cond": str(expr)},
        "solucion": {
            "intervalo_str": str(sol_set),
            "sympy_srepr": sp.srepr(sol_set),
        },
    }


def generar_diagnostico_precalculo(rng: random.Random) -> dict[str, Any]:
    """Genera reactivo parametrizado del diagnóstico de precálculo (Zill PDF pp. 16–19)."""
    area = rng.choice(["exponentes", "recta_perpendicular", "trigonometria_radianes", "logaritmos"])
    if area == "exponentes":
        a = rng.choice([2, 3, 5])
        n = rng.choice([2, 3])
        m = rng.choice([-1, 2])
        val = sp.Rational(a ** (n * m), 1)
        return {
            "tipo": "diagnostico_precalculo",
            "area": area,
            "tema_slug": "Que-es-el-Calculo",
            "enunciado": f"Evalúa exactamente sin calculadora: ({a}^{n})^{m}",
            "unidades": "adimensional",
            "datos": {"base": a, "n": n, "m": m},
            "solucion": {"valor_exacto": str(val), "valor_num": float(val)},
        }
    if area == "recta_perpendicular":
        m1 = rng.choice([2, -3, 4, -2])
        m2 = sp.Rational(-1, m1)
        return {
            "tipo": "diagnostico_precalculo",
            "area": area,
            "tema_slug": "Analisis-Infinitesimal-y-Tangentes",
            "enunciado": f"Si una recta tiene pendiente m1 = {m1}, ¿cuál es la pendiente m2 de una recta perpendicular?",
            "unidades": "adimensional",
            "datos": {"m1": m1},
            "solucion": {"valor_exacto": str(m2), "valor_num": float(m2)},
        }
    if area == "trigonometria_radianes":
        deg = rng.choice([30, 45, 60, 120, 135, 150])
        rad = sp.Rational(deg, 180) * sp.pi
        return {
            "tipo": "diagnostico_precalculo",
            "area": area,
            "tema_slug": "Analisis-Infinitesimal-y-Tangentes",
            "enunciado": f"Convierte {deg}° a radianes (en función exacta de pi).",
            "unidades": "rad",
            "datos": {"grados": deg},
            "solucion": {"valor_exacto": str(rad), "valor_num": float(rad.evalf())},
        }
    b = rng.choice([2, 3, 10])
    k = rng.choice([2, 3, 4])
    x_val = b**k
    return {
        "tipo": "diagnostico_precalculo",
        "area": area,
        "tema_slug": "Que-es-el-Calculo",
        "enunciado": f"Calcula log_{b}({x_val}) sin calculadora.",
        "unidades": "adimensional",
        "datos": {"base": b, "argumento": x_val},
        "solucion": {"valor_exacto": str(k), "valor_num": float(k)},
    }


def generar_circulo_mohr_2d(rng: random.Random) -> dict[str, Any]:
    """Genera estado plano de esfuerzo (σx, σy, τxy) con centro, radio y principales enteros vía ternas pitagóricas."""
    cat_a, cat_b, hip = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17), (6, 8, 10)])
    escala = rng.choice([2, 5, 10])
    dx_half = cat_a * escala
    tau_xy = cat_b * escala * rng.choice([-1, 1])
    radio = hip * escala
    sigma_prom = rng.choice([-20, 0, 10, 20, 30, 40, 50])
    sigma_x = sigma_prom + dx_half
    sigma_y = sigma_prom - dx_half
    sigma_1 = sigma_prom + radio
    sigma_2 = sigma_prom - radio

    return {
        "tipo": "circulo_mohr_2d",
        "tema_slug": "Formula-Esfuerzos-Principales",
        "enunciado": (
            f"En un estado plano de esfuerzo se tiene σx = {sigma_x} MPa, σy = {sigma_y} MPa y τxy = {tau_xy} MPa. "
            "Calcula el esfuerzo promedio σ_prom (centro del círculo de Mohr), el esfuerzo cortante máximo en el plano τ_max "
            "y los esfuerzos principales σ1 >= σ2 en MPa."
        ),
        "unidades": "MPa",
        "datos": {"sigma_x": sigma_x, "sigma_y": sigma_y, "tau_xy": tau_xy},
        "solucion": {
            "sigma_prom": float(sigma_prom),
            "tau_max": float(radio),
            "sigma_1": float(sigma_1),
            "sigma_2": float(sigma_2),
        },
    }


def generar_viga_isostatica(rng: random.Random) -> dict[str, Any]:
    """Genera viga simplemente apoyada de claro L con carga distribuida w y puntual central P."""
    L = rng.choice([4, 6, 8, 10])
    w = rng.choice([10, 15, 20, 24, 30])
    P = rng.choice([0, 20, 40, 60])
    ra = (w * L) / 2.0 + P / 2.0
    rb = ra
    v_max = ra
    m_max = (w * (L**2)) / 8.0 + (P * L) / 4.0

    desc_p = f" y una carga puntual central P = {P} kN en x = {L/2:.1f} m" if P > 0 else ""
    return {
        "tipo": "viga_isostatica",
        "tema_slug": "Esfuerzo-Promedio-y-en-un-Punto",
        "enunciado": (
            f"Una viga simplemente apoyada de claro L = {L} m soporta una carga uniformemente distribuida "
            f"w = {w} kN/m{desc_p}. Determina la reacción vertical R_A (en kN), el cortante máximo V_max (en kN) "
            "y el momento flexionante máximo M_max en el centro del claro (en kN*m)."
        ),
        "unidades": "kN",
        "datos": {"L": L, "w": w, "P": P},
        "solucion": {
            "R_A": round(ra, 4),
            "R_B": round(rb, 4),
            "V_max": round(v_max, 4),
            "M_max": round(m_max, 4),
        },
    }


GENERADORES = {
    "tensor_cauchy": generar_tensor_cauchy,
    "esfuerzos_principales": generar_esfuerzos_principales,
    "desigualdades_zill": generar_desigualdad_zill,
    "diagnostico_precalculo": generar_diagnostico_precalculo,
    "circulo_mohr_2d": generar_circulo_mohr_2d,
    "viga_isostatica": generar_viga_isostatica,
}


def generar_ejercicio(tipo: str, seed: int | None = None) -> dict[str, Any]:
    if tipo not in GENERADORES:
        raise ValueError(f"Tipo desconocido '{tipo}'. Opciones: {sorted(GENERADORES)}")
    rng = random.Random(seed)
    return GENERADORES[tipo](rng)


def main() -> int:
    from jade_config import asegurar_utf8_stdio
    from yaml_utils import escribir_texto_atomico

    asegurar_utf8_stdio()
    parser = argparse.ArgumentParser(description="Generador de ejercicios parametrizados JADE.")
    parser.add_argument("--tipo", required=True, choices=sorted(GENERADORES))
    parser.add_argument("--seed", type=int, default=None, help="Semilla opcional para reproducibilidad.")
    parser.add_argument("-o", "--out", help="Archivo JSON opcional donde guardar el ejercicio.")
    args = parser.parse_args()

    ej = generar_ejercicio(args.tipo, seed=args.seed)
    out_str = json.dumps(ej, ensure_ascii=False, indent=2)
    if args.out:
        from pathlib import Path

        escribir_texto_atomico(Path(args.out), out_str + "\n")
    print(out_str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
