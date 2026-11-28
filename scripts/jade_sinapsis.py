"""Motor de sinapsis interdisciplinaria (GraphRAG asociativo + plasticidad Hebbiana) para JADE."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import networkx as nx

from jade_config import (
    ESTADO_JSON,
    INDICE_SEMANTICO_JSON,
    MATERIAS_DIR,
    MOC_SINAPSIS_MD,
    asegurar_utf8_stdio,
)
from verificar_formulas import normalizar_texto_busqueda
from yaml_utils import escribir_texto_atomico

_TIPOS_NODO_ESTUDIO = frozenset({"concepto", "formula", "procedimiento"})
_TIPOS_NODO_GRAFO = frozenset({"concepto", "formula", "procedimiento", "personaje"})

# Operadores matemáticos y físicos puente que conectan materias aparentemente separadas
_PATRONES_OPERADORES: dict[str, tuple[str, re.Pattern[str]]] = {
    "limite_infinitesimal": (
        "paso al límite infinitesimal (Δ → 0)",
        re.compile(r"\\lim\b|\\to\s*0|\\Delta\b|infinitesim", re.IGNORECASE),
    ),
    "derivada_razon_cambio": (
        "derivada / pendiente / razón de cambio",
        re.compile(r"\\frac\{d[A-Za-z]?\}|\bderivad|\btangente\b|\bsubtangente\b", re.IGNORECASE),
    ),
    "derivada_parcial": (
        "derivadas parciales de campo (∂)",
        re.compile(r"\\partial\b|ecuaciones diferenciales de equilibrio", re.IGNORECASE),
    ),
    "integral_acumulacion": (
        "integración / acumulación continua (∫ / Cavalieri)",
        re.compile(r"\\int\b|\bcavalieri\b|\bcuadratura\b|\barea bajo\b|\bcentroide\b", re.IGNORECASE),
    ),
    "sumatoria_superposicion": (
        "superposición / sumatoria discreta (∑)",
        re.compile(r"\\sum\b|superposici[oó]n|resultante", re.IGNORECASE),
    ),
    "vector_unitario_cosenos": (
        "vectores unitarios y cosenos directores",
        re.compile(r"\\hat\{?[uvijkabn]\}?|cosenos?\s+directores|\\cos\s*\\alpha", re.IGNORECASE),
    ),
    "producto_punto_proyeccion": (
        "proyección escalar / producto punto",
        re.compile(r"\\cdot\b|proyecci[oó]n\s+ortogonal|componente\s+normal", re.IGNORECASE),
    ),
    "producto_cruz_momento": (
        "producto vectorial / momento / par (×)",
        re.compile(r"\\times\b|\bvarignon\b|momento\s+est[aá]tico|\bvector\s+par\b", re.IGNORECASE),
    ),
    "matriz_tensor_determinante": (
        "álgebra matricial / determinantes / tensores",
        re.compile(r"\\begin\{(?:p|v|b)?matrix\}|\\det\b|\btensor\b|determinante", re.IGNORECASE),
    ),
    "autovalores_principales": (
        "valores/direcciones principales e invariantes",
        re.compile(r"\binvariantes?\b|esfuerzos?\s+principales|polinomio\s+caracter[ií]stico", re.IGNORECASE),
    ),
    "equilibrio_estatico": (
        "condiciones de equilibrio traslacional/rotacional",
        re.compile(r"\bequilibrio\b|\\sum\s*F|\\sum\s*M|tetraedro\s+de\s+cauchy", re.IGNORECASE),
    ),
    "desigualdad_cota": (
        "desigualdades, cotas y valor absoluto",
        re.compile(r"\\leq\b|\\geq\b|desigualdad|valor\s+absoluto|\bcota\b", re.IGNORECASE),
    ),
}

# Pares de operadores complementarios entre disciplinas (ej. sumatoria discreta en Estática <-> integral/límite en Cálculo)
_SINERGIAS_OPERADORES: list[tuple[str, str, str]] = [
    (
        "sumatoria_superposicion",
        "integral_acumulacion",
        "De fuerzas discretas (∑) a cargas distribuidas y centroides continuos (∫)",
    ),
    (
        "sumatoria_superposicion",
        "limite_infinitesimal",
        "De resultante sobre área finita (ΔP/ΔA) a intensidad puntual en el límite",
    ),
    (
        "equilibrio_estatico",
        "derivada_parcial",
        "Equilibrio estático aplicado a un elemento diferencial (∂σ/∂x + ... = 0)",
    ),
    (
        "producto_cruz_momento",
        "integral_acumulacion",
        "Teorema de Varignon extendido a primer momento de área y centroides",
    ),
    (
        "vector_unitario_cosenos",
        "matriz_tensor_determinante",
        "Cosenos directores transformando vectores fuerza en proyecciones tensoriales",
    ),
]


def _limpiar_ref(ref: str) -> str:
    m = re.search(r"\[\[([^\]|#]+)", str(ref))
    return m.group(1).strip() if m else str(ref).strip()


def _escribir_si_cambio(ruta: Path, contenido: str) -> bool:
    if ruta.is_file():
        try:
            if ruta.read_text(encoding="utf-8") == contenido:
                return False
        except OSError:
            pass
    escribir_texto_atomico(ruta, contenido)
    return True


def _cargar_indice_y_estado(
    indice: dict[str, Any] | None = None,
    estado: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if indice is None:
        if INDICE_SEMANTICO_JSON.is_file():
            indice = json.loads(INDICE_SEMANTICO_JSON.read_text(encoding="utf-8"))
        else:
            import indexar_boveda

            indice = indexar_boveda.construir_indice_semantico()
    if estado is None:
        if ESTADO_JSON.is_file():
            estado = json.loads(ESTADO_JSON.read_text(encoding="utf-8"))
        else:
            estado = {"temas": {}}
    return indice, estado


def extraer_huella_matematica(doc: dict[str, Any]) -> dict[str, Any]:
    """Detecta operadores matemáticos/físicos y vocabulario puente dentro de un documento indexado."""
    formulas_raw = " ".join(str(fm.get("latex", "")) for fm in doc.get("formulas", []))
    secciones_raw = " ".join(str(sec.get("texto", "")) for sec in doc.get("secciones", []))
    meta_raw = " ".join(
        [
            str(doc.get("slug", "")).replace("-", " "),
            " ".join(doc.get("aliases", [])),
            " ".join(doc.get("palabras_clave", [])),
            str(doc.get("extracto", "")),
        ]
    )
    universo = f"{meta_raw}\n{formulas_raw}\n{secciones_raw}"

    operadores: list[str] = []
    etiquetas_op: list[str] = []
    for clave, (etiqueta, patron) in _PATRONES_OPERADORES.items():
        if patron.search(universo):
            operadores.append(clave)
            etiquetas_op.append(etiqueta)

    kw_norm = {
        normalizar_texto_busqueda(k)
        for k in (doc.get("palabras_clave") or []) + (doc.get("aliases") or [])
        if len(normalizar_texto_busqueda(k)) >= 4
    }
    return {
        "operadores": operadores,
        "etiquetas_operadores": etiquetas_op,
        "keywords_norm": sorted(kw_norm),
    }


def _estado_sinapsis(dom_a: int, dom_b: int) -> str:
    if dom_a >= 3 and dom_b >= 3:
        return "activa"
    if max(dom_a, dom_b) >= 1:
        return "en_formacion"
    return "latente"


def _fuerza_hebbiana(peso_base: float, dom_a: int, dom_b: int, inter_materia: bool) -> float:
    """Regla de plasticidad Hebbiana: peso estructural + co-activación por el dominio real de Yeltsin."""
    act_conjunta = (max(0, min(5, dom_a)) / 5.0) * (max(0, min(5, dom_b)) / 5.0)
    act_parcial = 0.5 * ((max(0, min(5, dom_a)) + max(0, min(5, dom_b))) / 5.0)
    bono_inter = 0.08 if inter_materia else 0.0
    val = 0.55 * peso_base + 0.32 * act_conjunta + 0.13 * act_parcial + bono_inter
    return round(max(0.05, min(1.0, val)), 3)


def construir_red_sinaptica(
    indice: dict[str, Any] | None = None,
    estado: dict[str, Any] | None = None,
    incluir_latentes: bool = True,
) -> dict[str, Any]:
    """Construye el grafo de conocimiento completo (explícito + sinapsis latentes inter-materia)."""
    idx_data, est_data = _cargar_indice_y_estado(indice, estado)
    temas_est = est_data.get("temas", {})

    docs_by_slug: dict[str, dict[str, Any]] = {}
    huellas: dict[str, dict[str, Any]] = {}
    for doc in idx_data.get("documentos", []):
        tipo = str(doc.get("tipo") or "")
        if tipo not in _TIPOS_NODO_GRAFO:
            continue
        slug = doc["slug"]
        docs_by_slug[slug] = doc
        huellas[slug] = extraer_huella_matematica(doc)

    g_dir = nx.DiGraph()
    g_undir = nx.Graph()

    for slug, doc in docs_by_slug.items():
        tipo = str(doc.get("tipo") or "")
        materia = str(doc.get("materia") or ("Historia de la Ciencia" if tipo == "personaje" else "General"))
        info_t = temas_est.get(slug, {})
        dom = int(info_t.get("nivel_dominio", doc.get("dominio_usuario") or 0) or 0)
        attrs = {
            "slug": slug,
            "tipo": tipo,
            "materia": materia,
            "dominio": dom,
            "fuente_libro": _limpiar_ref(doc.get("fuente_libro") or ""),
            "capitulo_pagina": str(doc.get("capitulo_pagina") or ""),
            "operadores": huellas[slug]["operadores"],
            "etiquetas_operadores": huellas[slug]["etiquetas_operadores"],
        }
        g_dir.add_node(slug, **attrs)
        g_undir.add_node(slug, **attrs)

    def _registrar_arista(
        u: str,
        v: str,
        relacion: str,
        peso_base: float,
        explicita: bool,
        mecanismo: str,
    ) -> None:
        if u == v or u not in docs_by_slug or v not in docs_by_slug:
            return
        nu = g_undir.nodes[u]
        nv = g_undir.nodes[v]
        inter = (
            nu["tipo"] in _TIPOS_NODO_ESTUDIO
            and nv["tipo"] in _TIPOS_NODO_ESTUDIO
            and nu["materia"] != nv["materia"]
        )
        fuerza = _fuerza_hebbiana(peso_base, nu["dominio"], nv["dominio"], inter)
        est_sin = _estado_sinapsis(nu["dominio"], nv["dominio"])

        if relacion == "prerrequisito":
            g_dir.add_edge(u, v, relacion=relacion, fuerza=fuerza)
        elif explicita:
            g_dir.add_edge(u, v, relacion=relacion, fuerza=fuerza)

        if g_undir.has_edge(u, v):
            edge = g_undir[u][v]
            if explicita and not edge["explicita"]:
                edge["explicita"] = True
                edge["relacion"] = relacion
            if fuerza > edge["fuerza"]:
                edge["fuerza"] = fuerza
                edge["costo"] = round(1.15 - fuerza, 4)
            if mecanismo and mecanismo not in edge["mecanismos"]:
                edge["mecanismos"].append(mecanismo)
        else:
            g_undir.add_edge(
                u,
                v,
                relacion=relacion,
                explicita=explicita,
                inter_materia=inter,
                fuerza=fuerza,
                costo=round(1.15 - fuerza, 4),
                estado=est_sin,
                mecanismos=[mecanismo] if mecanismo else [],
            )

    # 1. Aristas explícitas declaradas en YAML y cuerpo Markdown
    for slug, doc in docs_by_slug.items():
        for raw_pre in doc.get("prerrequisitos") or []:
            pre = _limpiar_ref(raw_pre)
            _registrar_arista(pre, slug, "prerrequisito", 1.0, True, "Prerrequisito directo en el DAG")
        for raw_con in doc.get("conecta_con") or []:
            con = _limpiar_ref(raw_con)
            _registrar_arista(slug, con, "conecta_con", 0.86, True, "Vínculo conceptual explícito (conecta_con)")
        for raw_lnk in doc.get("enlaces") or []:
            lnk = _limpiar_ref(raw_lnk)
            if lnk in docs_by_slug and not g_undir.has_edge(slug, lnk):
                _registrar_arista(slug, lnk, "referencia_cuerpo", 0.72, True, "Referencia cruzada en el cuerpo de la nota")

    # 2. Descubrimiento determinista de sinapsis latentes inter-materia
    nodos_estudio = sorted(s for s, d in docs_by_slug.items() if str(d.get("tipo")) in _TIPOS_NODO_ESTUDIO)
    personajes_por_nodo: dict[str, set[str]] = {
        s: {
            nb
            for nb in g_undir.neighbors(s)
            if g_undir.nodes[nb]["tipo"] == "personaje"
        }
        for s in nodos_estudio
    }

    if incluir_latentes:
        candidatos_latentes: list[tuple[float, str, str, str]] = []
        for i, a in enumerate(nodos_estudio):
            na = g_undir.nodes[a]
            ops_a = set(na["operadores"])
            kws_a = set(huellas[a]["keywords_norm"])
            pers_a = personajes_por_nodo[a]

            for b in nodos_estudio[i + 1 :]:
                nb = g_undir.nodes[b]
                if na["materia"] == nb["materia"]:
                    continue
                if g_undir.has_edge(a, b) and g_undir[a][b]["explicita"]:
                    continue

                ops_b = set(nb["operadores"])
                kws_b = set(huellas[b]["keywords_norm"])
                pers_b = personajes_por_nodo[b]

                ops_comunes = sorted(ops_a & ops_b)
                pers_comunes = sorted(pers_a & pers_b)
                kws_comunes = sorted(kws_a & kws_b)

                sinergias: list[str] = []
                for op1, op2, desc_sin in _SINERGIAS_OPERADORES:
                    if (op1 in ops_a and op2 in ops_b) or (op2 in ops_a and op1 in ops_b):
                        sinergias.append(desc_sin)

                afinidad = 0.0
                razones: list[str] = []
                if ops_comunes:
                    afinidad += 0.22 * min(3, len(ops_comunes))
                    etiquetas = [_PATRONES_OPERADORES[k][0] for k in ops_comunes[:2]]
                    razones.append("Estructura compartida: " + ", ".join(etiquetas))
                if sinergias:
                    afinidad += 0.28
                    razones.append(sinergias[0])
                if pers_comunes:
                    afinidad += 0.18
                    razones.append("Puente histórico: " + ", ".join(f"[[{p}]]" for p in pers_comunes[:2]))
                if kws_comunes:
                    afinidad += 0.15 * min(2, len(kws_comunes))

                if afinidad >= 0.44 and razones:
                    peso_lat = min(0.78, round(afinidad, 3))
                    candidatos_latentes.append((peso_lat, a, b, " · ".join(razones[:2])))

        candidatos_latentes.sort(key=lambda x: (-x[0], x[1], x[2]))
        # Mantener la red limpia y significativa: máximo 3 puentes latentes por nodo
        conteo_lat_nodo: dict[str, int] = {}
        for peso_lat, a, b, mec in candidatos_latentes:
            if conteo_lat_nodo.get(a, 0) >= 3 or conteo_lat_nodo.get(b, 0) >= 3:
                continue
            _registrar_arista(a, b, "sinapsis_latente", peso_lat, False, mec)
            conteo_lat_nodo[a] = conteo_lat_nodo.get(a, 0) + 1
            conteo_lat_nodo[b] = conteo_lat_nodo.get(b, 0) + 1

    puentes_explicitos: list[dict[str, Any]] = []
    puentes_latentes: list[dict[str, Any]] = []
    for u, v, ed in g_undir.edges(data=True):
        if not ed.get("inter_materia"):
            continue
        nu = g_undir.nodes[u]
        nv = g_undir.nodes[v]
        a_slug, b_slug = (u, v) if (nu["materia"], u) <= (nv["materia"], v) else (v, u)
        na, nb = g_undir.nodes[a_slug], g_undir.nodes[b_slug]
        item = {
            "nodo_a": a_slug,
            "materia_a": na["materia"],
            "dominio_a": na["dominio"],
            "nodo_b": b_slug,
            "materia_b": nb["materia"],
            "dominio_b": nb["dominio"],
            "explicita": bool(ed["explicita"]),
            "relacion": ed["relacion"],
            "fuerza_hebbiana": ed["fuerza"],
            "estado": ed["estado"],
            "mecanismo": " · ".join(ed.get("mecanismos") or []),
        }
        if ed["explicita"]:
            puentes_explicitos.append(item)
        else:
            puentes_latentes.append(item)

    orden_estado = {"activa": 0, "en_formacion": 1, "latente": 2}
    puentes_explicitos.sort(key=lambda x: (orden_estado[x["estado"]], -x["fuerza_hebbiana"], x["nodo_a"], x["nodo_b"]))
    puentes_latentes.sort(key=lambda x: (orden_estado[x["estado"]], -x["fuerza_hebbiana"], x["nodo_a"], x["nodo_b"]))

    return {
        "g_dir": g_dir,
        "g_undir": g_undir,
        "puentes_explicitos": puentes_explicitos,
        "puentes_latentes": puentes_latentes,
        "resumen": {
            "total_nodos": g_undir.number_of_nodes(),
            "total_aristas": g_undir.number_of_edges(),
            "puentes_inter_materia_explicitos": len(puentes_explicitos),
            "puentes_inter_materia_latentes": len(puentes_latentes),
            "sinapsis_activas_hoy": sum(1 for p in puentes_explicitos + puentes_latentes if p["estado"] == "activa"),
            "sinapsis_en_formacion": sum(1 for p in puentes_explicitos + puentes_latentes if p["estado"] == "en_formacion"),
        },
    }


def contexto_sinaptico_nodo(
    slug: str,
    red: dict[str, Any] | None = None,
    max_vecinos: int = 5,
) -> dict[str, Any]:
    """Devuelve la expansión 1-hop sináptica de un nodo para enriquecer búsquedas y tutoría."""
    red_actual = red or construir_red_sinaptica()
    g_undir: nx.Graph = red_actual["g_undir"]
    g_dir: nx.DiGraph = red_actual["g_dir"]

    if slug not in g_undir:
        return {}

    nodo = g_undir.nodes[slug]
    prereqs = [
        {
            "slug": p,
            "materia": g_dir.nodes[p]["materia"],
            "dominio": g_dir.nodes[p]["dominio"],
        }
        for p in sorted(g_dir.predecessors(slug))
        if g_dir.edges[p, slug].get("relacion") == "prerrequisito"
    ]
    habilita = [
        {
            "slug": s,
            "materia": g_dir.nodes[s]["materia"],
            "dominio": g_dir.nodes[s]["dominio"],
        }
        for s in sorted(g_dir.successors(slug))
        if g_dir.edges[slug, s].get("relacion") == "prerrequisito"
    ]

    formulas_vinc: list[str] = []
    puentes_inter: list[dict[str, Any]] = []
    for nb in g_undir.neighbors(slug):
        n_nb = g_undir.nodes[nb]
        ed = g_undir[slug][nb]
        if n_nb["tipo"] == "formula" and ed.get("explicita"):
            formulas_vinc.append(nb)
        if ed.get("inter_materia"):
            puentes_inter.append(
                {
                    "destino": nb,
                    "materia_destino": n_nb["materia"],
                    "dominio_destino": n_nb["dominio"],
                    "explicita": bool(ed["explicita"]),
                    "estado": ed["estado"],
                    "fuerza_hebbiana": ed["fuerza"],
                    "mecanismo": " · ".join(ed.get("mecanismos") or []),
                }
            )

    puentes_inter.sort(key=lambda x: (-int(x["explicita"]), -x["fuerza_hebbiana"], x["destino"]))
    return {
        "operadores_matematicos": nodo.get("operadores", []),
        "prerrequisitos_directos": prereqs[:max_vecinos],
        "habilita_directamente": habilita[:max_vecinos],
        "formulas_vinculadas": sorted(formulas_vinc)[:max_vecinos],
        "puentes_inter_materia": puentes_inter[:max_vecinos],
    }


def _resolver_conjunto_nodos(termino: str, g_undir: nx.Graph) -> list[str]:
    """Resuelve un término a uno o varios nodos (acepta slug exacto, parcial o nombre de materia)."""
    if termino in g_undir:
        return [termino]
    t_norm = normalizar_texto_busqueda(termino)
    por_materia = [
        n
        for n, d in g_undir.nodes(data=True)
        if d.get("tipo") in _TIPOS_NODO_ESTUDIO and t_norm in normalizar_texto_busqueda(str(d.get("materia", "")))
    ]
    if por_materia:
        return sorted(por_materia)
    por_slug = [
        n
        for n in g_undir.nodes
        if t_norm in normalizar_texto_busqueda(n.replace("-", " "))
    ]
    return sorted(por_slug)


def encontrar_ruta_sinaptica(
    origen: str,
    destino: str,
    red: dict[str, Any] | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Encuentra las rutas asociativas más fuertes entre dos conceptos o dos materias enteras."""
    red_actual = red or construir_red_sinaptica()
    g_undir: nx.Graph = red_actual["g_undir"]

    fuentes = _resolver_conjunto_nodos(origen, g_undir)
    metas = set(_resolver_conjunto_nodos(destino, g_undir))
    if not fuentes or not metas:
        return {
            "ok": False,
            "origen": origen,
            "destino": destino,
            "mensaje": "No se encontraron nodos coincidentes para origen o destino.",
            "rutas": [],
        }

    candidatas: list[tuple[float, list[str]]] = []
    vistas: set[tuple[str, ...]] = set()
    for s in fuentes:
        for t in metas:
            if s == t:
                continue
            try:
                path = nx.shortest_path(g_undir, source=s, target=t, weight="costo")
            except nx.NetworkXNoPath:
                continue
            key = tuple(path)
            if key in vistas:
                continue
            vistas.add(key)
            costo_total = sum(float(g_undir[path[i]][path[i + 1]]["costo"]) for i in range(len(path) - 1))
            # Premiar caminos cortos y cuyos extremos Yeltsin ya haya empezado a trabajar
            dom_bonus = 0.04 * (g_undir.nodes[s]["dominio"] + g_undir.nodes[t]["dominio"])
            score_orden = costo_total - dom_bonus
            candidatas.append((score_orden, path))

    candidatas.sort(key=lambda x: (x[0], len(x[1]), x[1][0]))
    rutas_formateadas: list[dict[str, Any]] = []
    for _, path in candidatas[:top_k]:
        pasos = []
        pendientes_estudio = []
        for idx_n, slug in enumerate(path):
            nd = g_undir.nodes[slug]
            if nd["tipo"] in _TIPOS_NODO_ESTUDIO and nd["dominio"] < 3:
                pendientes_estudio.append(slug)
            paso_info: dict[str, Any] = {
                "slug": slug,
                "materia": nd["materia"],
                "tipo": nd["tipo"],
                "dominio": nd["dominio"],
            }
            if idx_n + 1 < len(path):
                ed = g_undir[slug][path[idx_n + 1]]
                paso_info["hacia_siguiente"] = {
                    "relacion": ed["relacion"],
                    "explicita": ed["explicita"],
                    "fuerza_hebbiana": ed["fuerza"],
                    "mecanismo": " · ".join(ed.get("mecanismos") or []),
                }
            pasos.append(paso_info)
        rutas_formateadas.append(
            {
                "longitud_saltos": len(path) - 1,
                "lista_para_aplicar_hoy": len(pendientes_estudio) == 0,
                "eslabones_por_consolidar": pendientes_estudio,
                "cadena": path,
                "detalle_pasos": pasos,
            }
        )

    return {
        "ok": len(rutas_formateadas) > 0,
        "origen": origen,
        "destino": destino,
        "rutas": rutas_formateadas,
    }


def puentes_para_materia(materia: str, red: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Lista los puentes interdisciplinarios (explícitos y latentes) que entran o salen de una materia."""
    red_actual = red or construir_red_sinaptica()
    todos = red_actual["puentes_explicitos"] + red_actual["puentes_latentes"]
    salidas: list[dict[str, Any]] = []
    for p in todos:
        if p["materia_a"] == materia:
            salidas.append(
                {
                    "nodo_local": p["nodo_a"],
                    "nodo_remoto": p["nodo_b"],
                    "materia_remota": p["materia_b"],
                    "explicita": p["explicita"],
                    "estado": p["estado"],
                    "fuerza_hebbiana": p["fuerza_hebbiana"],
                    "mecanismo": p["mecanismo"],
                }
            )
        elif p["materia_b"] == materia:
            salidas.append(
                {
                    "nodo_local": p["nodo_b"],
                    "nodo_remoto": p["nodo_a"],
                    "materia_remota": p["materia_a"],
                    "explicita": p["explicita"],
                    "estado": p["estado"],
                    "fuerza_hebbiana": p["fuerza_hebbiana"],
                    "mecanismo": p["mecanismo"],
                }
            )
    orden_est = {"activa": 0, "en_formacion": 1, "latente": 2}
    salidas.sort(key=lambda x: (orden_est[x["estado"]], -int(x["explicita"]), -x["fuerza_hebbiana"], x["nodo_local"]))
    return salidas


def generar_moc_sinapsis(
    indice: dict[str, Any] | None = None,
    estado: dict[str, Any] | None = None,
) -> Path:
    """Genera/actualiza Conocimiento/Materias/MOC-Sinapsis.md con el mapa vivo de puentes interdisciplinarios."""
    red = construir_red_sinaptica(indice=indice, estado=estado, incluir_latentes=True)
    res = red["resumen"]
    exp = red["puentes_explicitos"]
    lat = red["puentes_latentes"]
    g_undir: nx.Graph = red["g_undir"]

    MATERIAS_DIR.mkdir(parents=True, exist_ok=True)
    marker = "<!-- JADE:NOTAS_MANUALES -->"
    notas_manuales = ""
    if MOC_SINAPSIS_MD.is_file():
        prev_txt = MOC_SINAPSIS_MD.read_text(encoding="utf-8")
        if marker in prev_txt:
            notas_manuales = prev_txt.split(marker, 1)[1].strip()

    lines = [
        "---",
        "tipo: moc",
        "materia: Interdisciplinaria",
        'aliases: ["MOC Sinapsis", "Red Sináptica", "Sinapsis Interdisciplinaria"]',
        "estado_fuente: verificado",
        "---",
        "",
        "# MOC — Red Sináptica Interdisciplinaria",
        "",
        f"> Mapa asociativo vivo autogenerado por JADE · **{res['puentes_inter_materia_explicitos']}** puentes consolidados · **{res['puentes_inter_materia_latentes']}** sinapsis latentes descubiertas · **{res['sinapsis_activas_hoy']}** activas hoy con tu dominio actual.",
        "",
        "## Cómo funciona esta red",
        "- **Sinapsis activa (`dominio >= 3` en ambos lados):** Ya dominas las dos piezas; podemos combinarlas de inmediato para resolver problemas creativos sin spoilers.",
        "- **Sinapsis en formación:** Ya iniciaste al menos un extremo del puente; sirve como intuición anticipatoria al estudiar la otra materia.",
        "- **Sinapsis latente:** Conexión matemática o física detectada en tu biblioteca lista para encenderse conforme avances en las páginas.",
        "",
    ]

    # Diagrama Mermaid de puentes inter-materia (top puentes explícitos + top latentes)
    aristas_mermaid = exp + lat[:8]
    if aristas_mermaid:
        nodos_involucrados: dict[str, list[str]] = {}
        for p in aristas_mermaid:
            nodos_involucrados.setdefault(p["materia_a"], [])
            if p["nodo_a"] not in nodos_involucrados[p["materia_a"]]:
                nodos_involucrados[p["materia_a"]].append(p["nodo_a"])
            nodos_involucrados.setdefault(p["materia_b"], [])
            if p["nodo_b"] not in nodos_involucrados[p["materia_b"]]:
                nodos_involucrados[p["materia_b"]].append(p["nodo_b"])

        lines.extend(["## Mapa visual de puentes entre disciplinas", "```mermaid", "flowchart LR"])
        node_ids: dict[str, str] = {}
        counter = 1
        for idx_m, (mat, slugs_m) in enumerate(sorted(nodos_involucrados.items()), start=1):
            lines.append(f'  subgraph M{idx_m}["{mat}"]')
            for s in sorted(slugs_m):
                nid = f"S{counter}"
                counter += 1
                node_ids[s] = nid
                dom = g_undir.nodes[s]["dominio"]
                lbl = s.replace("-", " ")
                lines.append(f'    {nid}["{lbl} ({dom}/5)"]')
            lines.append("  end")

        for p in aristas_mermaid:
            ua = node_ids[p["nodo_a"]]
            ub = node_ids[p["nodo_b"]]
            flecha = "<-->" if p["explicita"] else "-.->"
            lines.append(f"  {ua} {flecha} {ub}")

        lines.extend(
            [
                "  classDef dom fill:#14532d,stroke:#22c55e,color:#ffffff;",
                "  classDef prog fill:#1e3a5f,stroke:#38bdf8,color:#ffffff;",
                "  classDef pend fill:#18181b,stroke:#71717a,color:#e4e4e7;",
            ]
        )
        for s, nid in node_ids.items():
            dom = g_undir.nodes[s]["dominio"]
            cls = "dom" if dom >= 3 else ("prog" if dom >= 1 else "pend")
            lines.append(f"  class {nid} {cls};")
        lines.extend(["```", ""])

    if exp:
        lines.extend(
            [
                "## Puentes inter-materia consolidados",
                "| Nodo A | Materia A | Nodo B | Materia B | Fuerza Hebbiana | Estado |",
                "| :--- | :--- | :--- | :--- | :---: | :--- |",
            ]
        )
        for p in exp:
            lines.append(
                f"| [[{p['nodo_a']}]] ({p['dominio_a']}/5) | {p['materia_a']} | "
                f"[[{p['nodo_b']}]] ({p['dominio_b']}/5) | {p['materia_b']} | "
                f"`{p['fuerza_hebbiana']:.2f}` | {p['estado']} |"
            )
        lines.append("")

    if lat:
        lines.extend(
            [
                "## Sinapsis latentes descubiertas (estructura matemática compartida)",
                "| Nodo A | Materia A | Nodo B | Materia B | Mecanismo puente | Fuerza |",
                "| :--- | :--- | :--- | :--- | :--- | :---: |",
            ]
        )
        for p in lat[:12]:
            lines.append(
                f"| [[{p['nodo_a']}]] | {p['materia_a']} | [[{p['nodo_b']}]] | {p['materia_b']} | "
                f"{p['mecanismo']} | `{p['fuerza_hebbiana']:.2f}` |"
            )
        lines.append("")

    activas_o_formacion = [p for p in exp + lat if p["estado"] in ("activa", "en_formacion")]
    if activas_o_formacion:
        lines.append("## Síntesis creativas en tu frontera actual")
        for p in activas_o_formacion[:8]:
            etiqueta = "Lista hoy" if p["estado"] == "activa" else "En formación"
            lines.append(
                f"- **{etiqueta} ({p['materia_a']} ↔ {p['materia_b']}):** "
                f"[[{p['nodo_a']}]] + [[{p['nodo_b']}]] — *{p['mecanismo']}*"
            )
        lines.append("")

    lines.extend(
        [
            "## Enlaces rápidos",
            "- [[00-Indice|Índice general]] · [[MOC-Estatica|Estática]] · [[MOC-Resistencia-de-Materiales|Resistencia de Materiales]] · [[MOC-Calculo-Diferencial|Cálculo Diferencial]] · [[MOC-Personajes|Personajes]] · [[Glosario-y-Simbologia|Glosario]]",
            "",
            marker,
        ]
    )
    if notas_manuales:
        lines.extend([notas_manuales, ""])

    _escribir_si_cambio(MOC_SINAPSIS_MD, "\n".join(lines).rstrip() + "\n")
    return MOC_SINAPSIS_MD


def main() -> int:
    asegurar_utf8_stdio()
    parser = argparse.ArgumentParser(description="Motor de sinapsis interdisciplinaria de JADE.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_res = sub.add_parser("resumen", help="Muestra estadísticas y puentes inter-materia actuales.")
    p_res.add_argument("--construir-moc", action="store_true", help="Genera/actualiza MOC-Sinapsis.md en Obsidian.")

    p_tema = sub.add_parser("tema", help="Inspecciona el vecindario sináptico 1-hop de un nodo.")
    p_tema.add_argument("slug", help="Slug de la nota en Conocimiento/.")

    p_con = sub.add_parser("conectar", help="Busca rutas creativas entre dos temas o dos materias.")
    p_con.add_argument("origen", help="Slug o nombre de materia origen (ej. 'Estática').")
    p_con.add_argument("destino", help="Slug o nombre de materia destino (ej. 'Cálculo Diferencial').")
    p_con.add_argument("--top", type=int, default=3, help="Número máximo de rutas a mostrar.")

    args = parser.parse_args()
    if args.cmd == "resumen":
        red = construir_red_sinaptica()
        if args.construir_moc:
            moc_path = generar_moc_sinapsis()
            red["resumen"]["moc_generado"] = str(moc_path)
        salida = {
            "resumen": red["resumen"],
            "puentes_explicitos": red["puentes_explicitos"][:10],
            "puentes_latentes": red["puentes_latentes"][:10],
        }
        print(json.dumps(salida, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "tema":
        ctx = contexto_sinaptico_nodo(args.slug)
        print(json.dumps({"slug": args.slug, **ctx}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "conectar":
        rutas = encontrar_ruta_sinaptica(args.origen, args.destino, top_k=args.top)
        print(json.dumps(rutas, ensure_ascii=False, indent=2))
        return 0 if rutas.get("ok") else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
