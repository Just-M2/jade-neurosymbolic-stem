"""Servidor MCP nativo en memoria (FastMCP) y orquestador de flujos automáticos para JADE."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPTS_DIR.parents[1]
INGESTA_SCRIPTS = WORKSPACE_ROOT / ".agent" / "skills" / "ingestar-libro" / "scripts"
for _p in (str(SCRIPTS_DIR), str(INGESTA_SCRIPTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import banco_ejercicios
import indexar_boveda
import ingestar_pagina
import jade_sinapsis
import jade_state
import verificar_formulas
import verificar_respuesta
from jade_config import CONTENIDO_DIR, LIBROS_VAULT_DIR, STATE_LOCK_FILE, asegurar_utf8_stdio
from yaml_utils import bloqueo_archivo


def tool_plan_hoy(fecha: str | None = None, umbral: int = 3) -> dict[str, Any]:
    """Devuelve el plan diario priorizado (FSRS + SM-2, errores recientes, temas desbloqueados y avance de libros)."""
    est = jade_state.cargar_estado()
    jade_state.sincronizar_desde_boveda(est)
    f = dt.date.fromisoformat(fecha) if fecha else None
    return jade_state.generar_plan_hoy(est, fecha=f, umbral=umbral)


def tool_buscar_rag(
    consulta: str,
    limite: int = 8,
    tipo: str | None = None,
    materia: str | None = None,
    libro: str | None = None,
    solo_formulas: bool = False,
    incluir_sinapsis: bool = True,
    incluir_pdf: str | bool = "auto",
    solo_estudiado: bool = False,
) -> list[dict[str, Any]]:
    """Busca en el RAG híbrido v4 (FTS5 + LSA semántico + Grafo 1-Hop + PDFs bajo frontera de estudio)."""
    return indexar_boveda.buscar_en_indice(
        consulta,
        limite=limite,
        tipo=tipo,
        materia=materia,
        libro=libro,
        solo_formulas=solo_formulas,
        incluir_sinapsis=incluir_sinapsis,
        incluir_pdf=incluir_pdf,
        solo_estudiado=solo_estudiado,
    )


def tool_sinapsis_conectar(
    origen: str,
    destino: str | None = None,
    top: int = 3,
) -> dict[str, Any]:
    """Explora vecindario sináptico 1-hop de un tema o encuentra rutas creativas entre dos temas/materias."""
    if not destino:
        ctx = jade_sinapsis.contexto_sinaptico_nodo(origen)
        return {"slug": origen, **ctx}
    return jade_sinapsis.encontrar_ruta_sinaptica(origen, destino, top_k=top)


def tool_avanzar_libro(
    libro: str,
    pagina_estudio: int,
    ultima_archivada: int | None = None,
) -> dict[str, Any]:
    """Actualiza la frontera co-evolutiva ('Aprender Conmigo') de páginas estudiadas en un libro."""
    with bloqueo_archivo(STATE_LOCK_FILE):
        est = jade_state.cargar_estado()
        jade_state.sincronizar_desde_boveda(est)
        res = jade_state.avanzar_libro(
            libro,
            pagina_estudio=pagina_estudio,
            ultima_archivada=ultima_archivada,
            estado=est,
        )
        jade_state.guardar_estado(est)
        jade_state.sincronizar_obsidian(est)
        indexar_boveda.sincronizar_artefactos_boveda()
        return res


def tool_verificar_prerrequisitos(slug: str, umbral: int = 3, recursivo: bool = True) -> dict[str, Any]:
    """Comprueba en el DAG si todos los prerrequisitos de un tema cumplen el dominio mínimo."""
    est = jade_state.cargar_estado()
    jade_state.sincronizar_desde_boveda(est)
    return jade_state.verificar_prerrequisitos(est, slug, umbral=umbral, recursivo=recursivo)


def tool_registrar_evaluacion(
    slug: str,
    calidad: int,
    error_tipo: str | None = None,
    error_detalle: str | None = None,
    fecha: str | None = None,
) -> dict[str, Any]:
    """Registra una evaluación SM-2/FSRS, propaga crédito implícito FIRe en el DAG y sincroniza toda la bóveda."""
    with bloqueo_archivo(STATE_LOCK_FILE):
        est = jade_state.cargar_estado()
        jade_state.sincronizar_desde_boveda(est)
        f = dt.date.fromisoformat(fecha) if fecha else None
        res = jade_state.registrar_evaluacion(
            est,
            slug,
            calidad=calidad,
            fecha=f,
            error_tipo=error_tipo,
            error_detalle=error_detalle,
            propagar_grafo=True,
        )
        jade_state.guardar_estado(est)
        jade_state.sincronizar_obsidian(est, fecha=f)
        indexar_boveda.sincronizar_artefactos_boveda()
        return {"slug": slug, **res}


def tool_generar_ejercicio(tipo: str, seed: int | None = None) -> dict[str, Any]:
    """Genera un ejercicio parametrizado limpio del banco de ingeniería y cálculo."""
    return banco_ejercicios.generar_ejercicio(tipo, seed=seed)


def tool_verificar_respuesta(
    ejercicio: dict[str, Any],
    respuesta: dict[str, Any],
    registrar: bool = True,
) -> dict[str, Any]:
    """Verifica una respuesta con diagnóstico físico/dimensional y actualiza automáticamente SM-2/FSRS."""
    diag = verificar_respuesta.verificar(ejercicio, respuesta)
    if registrar and ejercicio.get("tema_slug"):
        calidad = 5 if diag["correcto"] else 1
        err_t = None if diag["correcto"] else diag["codigo_error"]
        err_d = None if diag["correcto"] else diag["pista"]
        reg = tool_registrar_evaluacion(
            ejercicio["tema_slug"],
            calidad=calidad,
            error_tipo=err_t,
            error_detalle=err_d,
        )
        diag["sm2_actualizado"] = {
            "slug": ejercicio["tema_slug"],
            "nivel_dominio": reg["nivel_dominio"],
            "proximo_repaso": reg["proximo_repaso"],
            "credito_implicito_propagado": reg.get("credito_implicito_propagado", []),
        }
    return diag


def tool_flujo_preparar_foto(
    ruta_imagen: str,
    libro_slug: str | None = None,
    dividir_doble: str = "auto",
) -> dict[str, Any]:
    """Flujo reactivo al recibir foto: mejora óptica + detección de fórmulas + estado actual del libro en 1 paso."""
    prep = ingestar_pagina.preparar_foto_libro(ruta_imagen, dividir_doble=dividir_doble)
    estado_libros: list[dict[str, Any]] = []
    if CONTENIDO_DIR.exists():
        for p in sorted(CONTENIDO_DIR.glob("*.md")):
            if libro_slug and libro_slug.lower() not in p.stem.lower():
                continue
            estado_libros.append(ingestar_pagina.estado_archivo_contenido(p))
    prep["estado_contenido_libros"] = estado_libros
    return prep


def tool_anexar_pagina(
    ruta_contenido: str,
    pagina: int,
    contenido_md: str,
    capitulo: str | None = None,
    seccion: str | None = None,
    ficha_libro: str | None = None,
    reemplazar: bool = False,
) -> dict[str, Any]:
    """Archiva una página validando LaTeX y sincroniza automáticamente índice incremental O(1), SQLite, MOCs y SM-2."""
    ficha_path = Path(ficha_libro) if ficha_libro else None
    if ficha_path is None and LIBROS_VAULT_DIR.exists():
        # Auto-descubrir ficha del libro si coincide el prefijo Autor-Año
        stem_pref = "-".join(Path(ruta_contenido).stem.split("-")[:2]).lower()
        for cand in LIBROS_VAULT_DIR.glob("*.md"):
            if cand.stem.lower().startswith(stem_pref):
                ficha_path = cand
                break
    return ingestar_pagina.anexar_pagina_contenido(
        Path(ruta_contenido),
        pagina=pagina,
        contenido_md=contenido_md,
        capitulo=capitulo,
        seccion=seccion,
        reemplazar=reemplazar,
        ficha_libro=ficha_path,
        reconstruir_indice=True,
    )


def tool_auditar_boveda(estricto: bool = False) -> dict[str, Any]:
    """Ejecuta auditoría determinista integral de YAML, enlaces, LaTeX, huérfanos e índice."""
    return indexar_boveda.auditar_boveda(estricto=estricto)


def tool_verificar_igualdad(lhs: str, rhs: str) -> dict[str, Any]:
    """Verifica simbólicamente con SymPy si dos expresiones son equivalentes."""
    return verificar_formulas.verificar_igualdad_sympy(lhs, rhs)


def crear_servidor_mcp() -> Any:
    """Construye la instancia FastMCP con todas las herramientas de JADE registradas en memoria."""
    from fastmcp import FastMCP

    mcp = FastMCP("jade-core")
    mcp.tool(name="jade_plan_hoy")(tool_plan_hoy)
    mcp.tool(name="jade_buscar_rag")(tool_buscar_rag)
    mcp.tool(name="jade_sinapsis_conectar")(tool_sinapsis_conectar)
    mcp.tool(name="jade_avanzar_libro")(tool_avanzar_libro)
    mcp.tool(name="jade_verificar_prerrequisitos")(tool_verificar_prerrequisitos)
    mcp.tool(name="jade_registrar_evaluacion")(tool_registrar_evaluacion)
    mcp.tool(name="jade_generar_ejercicio")(tool_generar_ejercicio)
    mcp.tool(name="jade_verificar_respuesta")(tool_verificar_respuesta)
    mcp.tool(name="jade_preparar_foto")(tool_flujo_preparar_foto)
    mcp.tool(name="jade_anexar_pagina")(tool_anexar_pagina)
    mcp.tool(name="jade_auditar_boveda")(tool_auditar_boveda)
    mcp.tool(name="jade_verificar_igualdad")(tool_verificar_igualdad)
    return mcp


def main() -> int:
    asegurar_utf8_stdio()
    parser = argparse.ArgumentParser(description="Servidor MCP en memoria y orquestador automático de JADE.")
    parser.add_argument("--self-test", action="store_true", help="Verifica que todas las herramientas MCP respondan en memoria.")
    parser.add_argument("--flujo-foto", help="Ejecuta el flujo automático de preparación óptica + estado de libro para una foto.")
    parser.add_argument("--libro", help="Filtro opcional de libro para --flujo-foto.")
    args = parser.parse_args()

    if args.flujo_foto:
        res = tool_flujo_preparar_foto(args.flujo_foto, libro_slug=args.libro)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.self_test:
        srv = crear_servidor_mcp()
        plan = tool_plan_hoy()
        hits = tool_buscar_rag("σ_n", limite=2)
        sinapsis = tool_sinapsis_conectar("Estática", "Cálculo Diferencial", top=1)
        eq = tool_verificar_igualdad("(x+1)^2", "x^2 + 2*x + 1")
        out = {
            "ok": True,
            "server_name": getattr(srv, "name", "jade-core"),
            "plan_repasos_vencidos": plan["total_repasos_vencidos"],
            "rag_hits": len(hits),
            "sinapsis_ok": bool(sinapsis.get("ok")),
            "sympy_ok": eq["equivalente"],
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    srv = crear_servidor_mcp()
    srv.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
