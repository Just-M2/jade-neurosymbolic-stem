"""Validador de fórmulas LaTeX, normalizador Unicode<->LaTeX y verificador simbólico (SymPy) para JADE."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from jade_config import CONOCIMIENTO_DIR, VAULT_ROOT

_UNICODE_MATH_MAP: dict[str, str] = {
    "σ": " sigma ",
    "Σ": " sum ",
    "τ": " tau ",
    "α": " alpha ",
    "β": " beta ",
    "γ": " gamma ",
    "δ": " delta ",
    "Δ": " delta ",
    "ε": " epsilon ",
    "ϵ": " epsilon ",
    "θ": " theta ",
    "λ": " lambda ",
    "μ": " mu ",
    "π": " pi ",
    "ρ": " rho ",
    "φ": " phi ",
    "ϕ": " phi ",
    "ω": " omega ",
    "Ω": " omega ",
    "∂": " partial ",
    "∞": " infty ",
    "≤": " le ",
    "≥": " ge ",
    "≠": " ne ",
    "≈": " approx ",
    "≡": " equiv ",
    "∈": " in ",
    "∉": " notin ",
    "⊂": " subset ",
    "⊆": " subseteq ",
    "∪": " cup ",
    "∩": " cap ",
    "→": " to ",
    "⇒": " implies ",
    "⟹": " implies ",
    "⇔": " iff ",
    "⟺": " iff ",
    "√": " sqrt ",
    "·": " cdot ",
    "×": " times ",
    "‖": " norm ",
    "ℕ": " mathbb_n ",
    "ℤ": " mathbb_z ",
    "ℚ": " mathbb_q ",
    "ℝ": " mathbb_r ",
    "𝕀": " mathbb_i ",
    "₀": "_0",
    "₁": "_1",
    "₂": "_2",
    "₃": "_3",
    "₄": "_4",
    "₅": "_5",
    "₆": "_6",
    "₇": "_7",
    "₈": "_8",
    "₉": "_9",
    "ₙ": "_n",
    "ₜ": "_t",
    "ᵢ": "_i",
    "ⱼ": "_j",
    "⁰": "^0",
    "¹": "^1",
    "²": "^2",
    "³": "^3",
    "⁴": "^4",
    "⁵": "^5",
    "⁶": "^6",
    "⁷": "^7",
    "⁸": "^8",
    "⁹": "^9",
}

_LATEX_WRAPPER_RE = re.compile(
    r"\\(?:vec|hat|bar|tilde|dot|ddot|overline|underline|mathbf|mathrm|mathit|mathcal|operatorname|text|textbf|textit|displaystyle)\b"
)
_LATEX_SPACE_RE = re.compile(r"\\(?:qquad|quad|,|;|!|:| )")
_LATEX_DELIM_RE = re.compile(r"\\(?:left|right|big|Big|bigg|Bigg)\b")
_PAT_EQ_TAIL = re.compile(r"(?:\\qquad|\\quad|\s)+\(([0-9]+(?:\.[0-9]+)+(?:\s*,\s*[0-9]+(?:\.[0-9]+)+)*)\)\s*$")
_PAT_FORBIDDEN_MATH_UNICODE = re.compile(r"[\ufffd\u2080-\u209c\u20d0-\u20ff]")
_PAT_OCR_PRIME = re.compile(r"[A-Za-z)\]]¿\s*\(")


def normalizar_texto_busqueda(texto: str) -> str:
    """Elimina tildes/diacríticos, convierte a minúsculas y colapsa espacios."""
    nfd = unicodedata.normalize("NFD", texto.lower())
    sin_tildes = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", sin_tildes).strip()


def normalizar_math_para_busqueda(expr: str) -> str:
    """Normaliza notación Unicode y LaTeX a tokens canónicos buscables (ej. `σ_n` == `\\vec{\\sigma}_n`)."""
    s = expr
    for ch, rep in _UNICODE_MATH_MAP.items():
        if ch in s:
            s = s.replace(ch, rep)
    # Normalizar \mathbb{R} -> mathbb_r antes de quitar macros
    s = re.sub(r"\\mathbb\{([A-Za-z])\}", lambda m: f" mathbb_{m.group(1).lower()} ", s)
    s = _LATEX_WRAPPER_RE.sub("", s)
    s = _LATEX_DELIM_RE.sub("", s)
    s = _LATEX_SPACE_RE.sub(" ", s)
    # Quitar barra invertida de comandos restantes (\sigma -> sigma, \partial -> partial)
    s = re.sub(r"\\([A-Za-z]+)", r" \1 ", s)
    # Simplificar llaves en subíndices/superíndices: _{11} -> _11, ^{2} -> ^2
    s = re.sub(r"_\s*\{([A-Za-z0-9,]+)\}", r"_\1", s)
    s = re.sub(r"\^\s*\{([A-Za-z0-9,+-]+)\}", r"^\1", s)
    # Pegar subíndice tras símbolo griego: "sigma _n" -> "sigma_n", "sigma _11" -> "sigma_11"
    s = re.sub(r"\b([A-Za-z]+)\s+_\s*([A-Za-z0-9]+)", r"\1_\2", s)
    s = re.sub(r"\b([A-Za-z]+)\s+\^\s*([A-Za-z0-9]+)", r"\1^\2", s)
    s = s.replace("{", " ").replace("}", " ").replace("||", " norm ")
    s = normalizar_texto_busqueda(s)
    return re.sub(r"\s+", " ", s).strip()


def _enmascarar_codigo_preservando_lineas(texto: str) -> str:
    """Reemplaza bloques ```...``` e inline `...` por espacios conservando saltos de línea."""
    out: list[str] = []
    i = 0
    n = len(texto)
    in_fence = False
    fence_marker = ""

    lines = texto.splitlines(keepends=True)
    masked_lines: list[str] = []
    for ln in lines:
        stripped = ln.lstrip()
        if not in_fence and (stripped.startswith("```") or stripped.startswith("~~~")):
            in_fence = True
            fence_marker = stripped[:3]
            masked_lines.append("\n" if ln.endswith("\n") else "")
            continue
        if in_fence:
            if stripped.startswith(fence_marker):
                in_fence = False
                fence_marker = ""
            masked_lines.append("\n" if ln.endswith("\n") else "")
            continue

        # Enmascarar código inline `...` preservando longitud
        def _blank_inline(m: re.Match[str]) -> str:
            return " " * len(m.group(0))

        masked_lines.append(re.sub(r"`[^`\n]+`", _blank_inline, ln))
    return "".join(masked_lines)


def _linea_en_offset(texto: str, offset: int) -> int:
    return texto.count("\n", 0, offset) + 1


def extraer_formulas_markdown(texto: str) -> list[dict[str, Any]]:
    """Extrae fórmulas display (`$$...$$`) e inline relevantes (`$...$`) con número de línea y normalización."""
    clean = _enmascarar_codigo_preservando_lineas(texto)
    formulas: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []

    # 1. Bloques display $$...$$
    for m in re.finditer(r"(?<!\\)\$\$(.+?)(?<!\\)\$\$", clean, flags=re.S):
        raw_expr = " ".join(m.group(1).split()).strip()
        if not raw_expr:
            continue
        occupied.append((m.start(), m.end()))
        linea = _linea_en_offset(clean, m.start())
        num_ec = None
        m_num = _PAT_EQ_TAIL.search(raw_expr)
        if m_num:
            num_ec = m_num.group(1)
        formulas.append(
            {
                "tipo": "display",
                "linea": linea,
                "latex": raw_expr,
                "numero_ec": num_ec,
                "norm": normalizar_math_para_busqueda(raw_expr),
            }
        )

    # 2. Inline $...$ significativos (evitando dinero y variables triviales de 1 letra sin operador)
    def _en_display(pos: int) -> bool:
        return any(a <= pos < b for a, b in occupied)

    vistos_inline: set[str] = set()
    for m in re.finditer(r"(?<!\\)(?<!\$)\$(?!\$)([^$\n]+?)(?<!\\)(?<!\$)\$(?!\$)", clean):
        if _en_display(m.start()):
            continue
        raw_expr = m.group(1).strip()
        if len(raw_expr) < 3:
            continue
        # Exigir al menos un comando LaTeX, subíndice, superíndice u operador matemático
        if not re.search(r"[\\_^=<>+\-*/]|\\frac|\\lim|\\int", raw_expr):
            continue
        norm = normalizar_math_para_busqueda(raw_expr)
        if not norm or norm in vistos_inline:
            continue
        vistos_inline.add(norm)
        formulas.append(
            {
                "tipo": "inline",
                "linea": _linea_en_offset(clean, m.start()),
                "latex": raw_expr,
                "numero_ec": None,
                "norm": norm,
            }
        )

    return formulas


def _verificar_bloque_latex(expr: str, linea: int, archivo: str) -> list[dict[str, Any]]:
    errores: list[dict[str, Any]] = []

    # 1. Balance de llaves { } ignorando \{ y \}
    depth = 0
    i = 0
    while i < len(expr):
        ch = expr[i]
        if ch == "\\" and i + 1 < len(expr):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                errores.append(
                    {
                        "archivo": archivo,
                        "linea": linea,
                        "codigo": "LATEX_LLAVES_DESBALANCEADAS",
                        "detalle": "Llave de cierre '}' sin apertura correspondiente.",
                        "fragmento": expr[:90],
                    }
                )
                break
        i += 1
    if depth > 0:
        errores.append(
            {
                "archivo": archivo,
                "linea": linea,
                "codigo": "LATEX_LLAVES_DESBALANCEADAS",
                "detalle": f"Faltan {depth} llave(s) de cierre '}}'.",
                "fragmento": expr[:90],
            }
        )

    # 2. Balance \begin{env} / \end{env}
    stack: list[str] = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", expr):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
        else:
            if not stack or stack[-1] != env:
                errores.append(
                    {
                        "archivo": archivo,
                        "linea": linea,
                        "codigo": "LATEX_ENTORNO_DESBALANCEADO",
                        "detalle": f"\\end{{{env}}} no coincide con entorno abierto ({stack[-1] if stack else 'ninguno'}).",
                        "fragmento": expr[:90],
                    }
                )
                break
            stack.pop()
    if stack:
        errores.append(
            {
                "archivo": archivo,
                "linea": linea,
                "codigo": "LATEX_ENTORNO_DESBALANCEADO",
                "detalle": f"Entorno(s) sin cerrar: {stack}.",
                "fragmento": expr[:90],
            }
        )

    # 3. Balance \left / \right
    left_n = len(re.findall(r"\\left(?![A-Za-z])", expr))
    right_n = len(re.findall(r"\\right(?![A-Za-z])", expr))
    if left_n != right_n:
        errores.append(
            {
                "archivo": archivo,
                "linea": linea,
                "codigo": "LATEX_LEFT_RIGHT_DESBALANCEADO",
                "detalle": f"Conteo desigual: {left_n} \\left vs {right_n} \\right.",
                "fragmento": expr[:90],
            }
        )

    # 4. Glifos Unicode prohibidos o artefactos OCR dentro de fórmulas LaTeX
    m_bad = _PAT_FORBIDDEN_MATH_UNICODE.search(expr)
    if m_bad:
        errores.append(
            {
                "archivo": archivo,
                "linea": linea,
                "codigo": "LATEX_UNICODE_PROHIBIDO",
                "detalle": f"Carácter Unicode no permitido dentro de LaTeX: U+{ord(m_bad.group(0)):04X}.",
                "fragmento": expr[:90],
            }
        )
    if _PAT_OCR_PRIME.search(expr):
        errores.append(
            {
                "archivo": archivo,
                "linea": linea,
                "codigo": "LATEX_ARTEFACTO_OCR",
                "detalle": "Posible artefacto OCR/PDF '¿' en lugar de apóstrofe de derivada (').",
                "fragmento": expr[:90],
            }
        )

    return errores


def auditar_latex_texto(texto: str, archivo: str = "<texto>") -> list[dict[str, Any]]:
    """Audita delimitadores y sintaxis estructural de todas las fórmulas LaTeX de un Markdown."""
    clean = _enmascarar_codigo_preservando_lineas(texto)
    errores: list[dict[str, Any]] = []

    # 1. Revisar balance de $$
    dd_matches = list(re.finditer(r"(?<!\\)\$\$", clean))
    if len(dd_matches) % 2 != 0:
        last_line = _linea_en_offset(clean, dd_matches[-1].start())
        errores.append(
            {
                "archivo": archivo,
                "linea": last_line,
                "codigo": "LATEX_DISPLAY_SIN_CERRAR",
                "detalle": f"Número impar ({len(dd_matches)}) de delimitadores '$$' en el documento.",
                "fragmento": "",
            }
        )

    # Extraer y validar pares $$...$$, luego enmascararlos para revisar $ inline por línea
    chars = list(clean)
    for idx in range(0, len(dd_matches) - 1, 2):
        s_m = dd_matches[idx]
        e_m = dd_matches[idx + 1]
        expr = clean[s_m.end() : e_m.start()]
        linea = _linea_en_offset(clean, s_m.start())
        errores.extend(_verificar_bloque_latex(expr, linea, archivo))
        for k in range(s_m.start(), e_m.end()):
            if chars[k] != "\n":
                chars[k] = " "

    sin_display = "".join(chars)
    for num_linea, ln in enumerate(sin_display.splitlines(), start=1):
        # Ignorar \$ escapados y cualquier $$ suelto ya reportado
        if "$$" in ln:
            continue
        singles = list(re.finditer(r"(?<!\\)\$", ln))
        if len(singles) % 2 != 0:
            errores.append(
                {
                    "archivo": archivo,
                    "linea": num_linea,
                    "codigo": "LATEX_INLINE_SIN_CERRAR",
                    "detalle": "Delimitador '$' inline sin cerrar en esta línea.",
                    "fragmento": ln.strip()[:90],
                }
            )
            continue
        for idx in range(0, len(singles) - 1, 2):
            expr = ln[singles[idx].end() : singles[idx + 1].start()]
            errores.extend(_verificar_bloque_latex(expr, num_linea, archivo))

    return errores


def auditar_latex_boveda(vault_root: Path = VAULT_ROOT) -> list[dict[str, Any]]:
    """Audita la sintaxis LaTeX de todas las notas Markdown en Conocimiento/."""
    conocimiento = vault_root / "Conocimiento"
    if not conocimiento.exists():
        return []
    errores: list[dict[str, Any]] = []
    for path in sorted(conocimiento.rglob("*.md")):
        if "_Plantillas" in path.parts:
            continue
        rel = str(path.relative_to(vault_root)).replace("\\", "/")
        txt = path.read_text(encoding="utf-8")
        errores.extend(auditar_latex_texto(txt, archivo=rel))
    return errores


def verificar_igualdad_sympy(lhs_str: str, rhs_str: str) -> dict[str, Any]:
    """Verifica simbólicamente con SymPy si dos expresiones matemáticas son equivalentes (detección de erratas)."""
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    transforms = standard_transformations + (implicit_multiplication_application,)
    local_dict = {
        "e": sp.E,
        "pi": sp.pi,
        "sen": sp.sin,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "ln": sp.log,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "exp": sp.exp,
        "abs": sp.Abs,
    }
    lhs = parse_expr(lhs_str.replace("^", "**"), local_dict=local_dict, transformations=transforms)
    rhs = parse_expr(rhs_str.replace("^", "**"), local_dict=local_dict, transformations=transforms)
    diff = sp.simplify(sp.expand(lhs - rhs))
    equivalente = bool(diff == 0)

    if not equivalente:
        try:
            diff_trig = sp.trigsimp(diff)
            if diff_trig == 0:
                equivalente = True
                diff = diff_trig
        except Exception:
            pass

    return {
        "equivalente": equivalente,
        "lhs": str(lhs),
        "rhs": str(rhs),
        "diferencia_simplificada": str(diff),
        "lhs_latex": sp.latex(lhs),
        "rhs_latex": sp.latex(rhs),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Auditor LaTeX y verificador simbólico de fórmulas para JADE.")
    parser.add_argument("--auditar-boveda", action="store_true", help="Audita la sintaxis LaTeX en toda la bóveda Obsidian.")
    parser.add_argument("--archivo", help="Audita la sintaxis LaTeX de un archivo Markdown específico.")
    parser.add_argument("--verificar-igualdad", nargs=2, metavar=("LHS", "RHS"), help="Verifica si LHS == RHS con SymPy.")
    parser.add_argument("--normalizar", help="Muestra la forma normalizada de búsqueda para una fórmula o símbolo.")
    args = parser.parse_args()

    if args.auditar_boveda:
        errs = auditar_latex_boveda()
        print(json.dumps({"ok": len(errs) == 0, "total_errores": len(errs), "errores": errs}, ensure_ascii=False, indent=2))
        return 0 if not errs else 1

    if args.archivo:
        p = Path(args.archivo)
        errs = auditar_latex_texto(p.read_text(encoding="utf-8"), archivo=str(p))
        print(json.dumps({"ok": len(errs) == 0, "total_errores": len(errs), "errores": errs}, ensure_ascii=False, indent=2))
        return 0 if not errs else 1

    if args.verificar_igualdad:
        res = verificar_igualdad_sympy(args.verificar_igualdad[0], args.verificar_igualdad[1])
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res["equivalente"] else 1

    if args.normalizar:
        print(normalizar_math_para_busqueda(args.normalizar))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
