"""
orchestrator.py
Orquestador del sistema Agentic GraphRAG.

Coordina el flujo entre los tres agentes:
  1. RetrievalAgent  → recupera contexto (vectorial + grafo)
  2. AnswerAgent     → genera la respuesta con el contexto
  3. GraphAgent      → valida y refina la respuesta contra la ontología

Flujo:
  Query → [RetrievalAgent] → context
       → [AnswerAgent]     → draft_answer
       → [GraphAgent]      → validated/refined_answer
       → Response + Trace
"""

import time
from typing import Dict, List
import networkx as nx
from openai import OpenAI
import chromadb

from src.agents import retrieval_agent, answer_agent, graph_agent


def run_pipeline(
    client: OpenAI,
    collection: chromadb.Collection,
    graph: nx.DiGraph,
    query: str,
    verbose: bool = False
) -> Dict:
    """
    Ejecuta el pipeline completo de Agentic GraphRAG para una consulta.

    Retorna el resultado completo con:
      - answer: respuesta final
      - trace: trazabilidad completa de todos los pasos
      - metrics: métricas de la ejecución
      - sources: documentos fuente utilizados
    """
    trace = []
    start_time = time.time()

    trace.append({
        "step": 0,
        "event": "pipeline_start",
        "query": query,
        "timestamp": start_time
    })

    # ── PASO 1: Recuperación de contexto ──────────────────────────────────────
    if verbose:
        print("  [1/3] RetrievalAgent: búsqueda híbrida...")

    retrieval_result = retrieval_agent.run(
        client=client,
        collection=collection,
        graph=graph,
        query=query,
        n_vector_results=5,
        n_graph_concepts=8,
        trace=trace
    )

    # ── PASO 2: Generación de respuesta ───────────────────────────────────────
    if verbose:
        print("  [2/3] AnswerAgent: generando respuesta...")

    answer_result = answer_agent.run(
        client=client,
        query=query,
        context=retrieval_result["combined_context"],
        trace=trace
    )

    # ── PASO 3: Validación y refinamiento por grafo ───────────────────────────
    if verbose:
        print("  [3/3] GraphAgent: validando contra ontología...")

    graph_result = graph_agent.run(
        client=client,
        graph=graph,
        query=query,
        answer=answer_result["answer"],
        query_terms=retrieval_result["query_terms"],
        trace=trace
    )

    elapsed = round(time.time() - start_time, 2)

    trace.append({
        "step": "final",
        "event": "pipeline_complete",
        "elapsed_seconds": elapsed,
        "was_refined": graph_result["was_refined"]
    })

    # ── Compilar resultado final ───────────────────────────────────────────────
    return {
        "query": query,
        "answer": graph_result["refined_answer"],
        "was_refined": graph_result["was_refined"],
        "sources": retrieval_result["sources"],
        "graph_score": graph_result["graph_score"],
        "covered_concepts": graph_result["covered_concepts"],
        "missing_concepts": graph_result["missing_concepts"],
        "graph_paths": graph_result["graph_paths"],
        "vector_results": retrieval_result["vector_results"],
        "tokens_used": answer_result["tokens_used"],
        "elapsed_seconds": elapsed,
        "trace": trace
    }


def format_result(result: Dict) -> str:
    """Formatea el resultado para mostrar en consola."""
    lines = [
        "\n" + "=" * 60,
        f"PREGUNTA: {result['query']}",
        "=" * 60,
        "",
        "RESPUESTA:",
        result["answer"],
        "",
        "─" * 60,
        f"Fuentes consultadas : {', '.join(result['sources']) or 'N/A'}",
        f"Cobertura del grafo : {result['graph_score']:.1%}",
        f"Respuesta refinada  : {'Sí' if result['was_refined'] else 'No'}",
        f"Conceptos cubiertos : {', '.join(result['covered_concepts'][:4]) or 'N/A'}",
        f"Tiempo de respuesta : {result['elapsed_seconds']}s",
        f"Tokens usados       : {result['tokens_used']}",
    ]
    if result["graph_paths"]:
        lines.append(f"Caminos en el grafo : {' | '.join(result['graph_paths'][:2])}")
    lines.append("=" * 60)
    return "\n".join(lines)


def format_trace(trace: List[Dict]) -> str:
    """Formatea la traza de ejecución para mostrar en consola."""
    lines = ["\n📋 TRAZABILIDAD DE EJECUCIÓN:"]
    for i, step in enumerate(trace):
        agent = step.get("agent", step.get("event", "system"))
        action = step.get("action", step.get("event", ""))
        # Mostrar info relevante de cada paso
        details = {k: v for k, v in step.items()
                   if k not in ("agent", "action", "event", "timestamp", "step")}
        detail_str = " | ".join(f"{k}={v}" for k, v in list(details.items())[:3])
        lines.append(f"  [{i+1:02d}] {agent} → {action}: {detail_str}")
    return "\n".join(lines)
