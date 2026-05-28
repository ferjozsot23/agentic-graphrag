"""
graph_agent.py
Agente de Grafo: valida y enriquece la respuesta usando la ontología del grafo.
Este agente es el componente central del "GraphRAG" — alinea la respuesta
del LLM con el conocimiento estructurado del grafo.
"""

from typing import List, Dict
import networkx as nx
from openai import OpenAI

from src.knowledge_graph import validate_answer_with_graph, find_relevant_concepts


AGENT_NAME = "GraphAgent"


def run(
    client: OpenAI,
    graph: nx.DiGraph,
    query: str,
    answer: str,
    query_terms: List[str],
    trace: List = None
) -> Dict:
    """
    Ejecuta el agente de validación por grafo.

    Roles:
    1. VALIDACIÓN: verifica si la respuesta está alineada con la ontología
    2. DETECCIÓN DE HUECOS: identifica conceptos del grafo no cubiertos
    3. CORRECCIÓN: si el score es bajo, solicita al LLM que refine la respuesta

    Retorna:
      - validation: resultado de la validación contra el grafo
      - refined_answer: respuesta corregida (si aplica)
      - was_refined: booleano
      - graph_score: puntuación de cobertura del grafo (0-1)
    """
    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "start",
            "query": query,
            "answer_length": len(answer)
        })

    # ── 1. Validar la respuesta contra el grafo ────────────────────────────────
    validation = validate_answer_with_graph(graph, answer, query_terms)

    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "validation",
            "graph_score": validation["graph_score"],
            "covered": validation["covered_concepts"],
            "missing": validation["missing_concepts"],
            "paths": validation["paths"]
        })

    # ── 2. Decidir si refinar la respuesta ────────────────────────────────────
    # Se refina si el score de cobertura del grafo es bajo (< 0.4)
    # o si hay conceptos críticos faltantes
    was_refined = False
    refined_answer = answer

    if validation["graph_score"] < 0.4 and validation["missing_concepts"]:
        refined_answer = _refine_answer(
            client, query, answer, validation, graph, query_terms
        )
        was_refined = True

        if trace is not None:
            trace.append({
                "agent": AGENT_NAME,
                "action": "refinement",
                "reason": f"graph_score={validation['graph_score']} < 0.4",
                "missing_concepts": validation["missing_concepts"]
            })

        # Re-validar la respuesta refinada
        validation_refined = validate_answer_with_graph(graph, refined_answer, query_terms)
        if trace is not None:
            trace.append({
                "agent": AGENT_NAME,
                "action": "revalidation",
                "new_graph_score": validation_refined["graph_score"],
                "improvement": validation_refined["graph_score"] - validation["graph_score"]
            })
        validation = validation_refined

    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "complete",
            "final_graph_score": validation["graph_score"],
            "was_refined": was_refined
        })

    return {
        "validation": validation,
        "refined_answer": refined_answer,
        "was_refined": was_refined,
        "graph_score": validation["graph_score"],
        "covered_concepts": validation["covered_concepts"],
        "missing_concepts": validation["missing_concepts"],
        "graph_paths": validation["paths"]
    }


def _refine_answer(
    client: OpenAI,
    query: str,
    original_answer: str,
    validation: Dict,
    graph: nx.DiGraph,
    query_terms: List[str]
) -> str:
    """
    Solicita al LLM que refine la respuesta incorporando los conceptos
    del grafo que no fueron cubiertos originalmente.
    """
    # Obtener descripciones de los conceptos faltantes del grafo
    missing_info = []
    for concept_label in validation["missing_concepts"][:5]:
        nodes = find_relevant_concepts(graph, [concept_label], top_k=3)
        for n in nodes[:1]:
            desc = n.get("descripcion", "")
            if desc:
                missing_info.append(f"- {n['label']}: {desc}")

    missing_str = "\n".join(missing_info) if missing_info else \
        ", ".join(validation["missing_concepts"])

    paths_str = "\n".join(validation["paths"]) if validation["paths"] else "N/A"

    prompt = f"""Tienes una respuesta a la pregunta del usuario que NO cubre todos los conceptos relevantes del grafo de conocimiento institucional.

Pregunta del usuario: {query}

Respuesta original:
{original_answer}

Conceptos del grafo de conocimiento NO cubiertos en la respuesta:
{missing_str}

Caminos relevantes en el grafo:
{paths_str}

Por favor, mejora la respuesta incorporando los conceptos faltantes si son relevantes para la pregunta.
Mantén la respuesta clara, precisa y en español. No repitas información ya presente."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "Eres un asistente experto en normativas institucionales de la USFQ. Mejoras respuestas incorporando información del grafo de conocimiento."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
        max_tokens=600
    )
    return response.choices[0].message.content.strip()
