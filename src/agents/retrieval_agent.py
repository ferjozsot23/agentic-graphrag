"""
retrieval_agent.py
Agente de Recuperación: realiza búsqueda híbrida (vectorial + grafo)
para obtener el contexto más relevante para una consulta.
"""

from typing import List, Dict, Tuple
import networkx as nx
from openai import OpenAI
import chromadb

from src.vector_store import semantic_search
from src.knowledge_graph import find_relevant_concepts, get_concept_context


AGENT_NAME = "RetrievalAgent"


def run(
    client: OpenAI,
    collection: chromadb.Collection,
    graph: nx.DiGraph,
    query: str,
    n_vector_results: int = 5,
    n_graph_concepts: int = 8,
    trace: List = None
) -> Dict:
    """
    Ejecuta el agente de recuperación.

    Estrategia híbrida:
    1. Búsqueda vectorial: encuentra chunks semánticamente similares
    2. Expansión por grafo: encuentra conceptos relacionados en la ontología
    3. Combina ambos resultados para enriquecer el contexto

    Retorna:
      - vector_results: chunks del vector store
      - graph_concepts: conceptos relevantes del grafo
      - graph_context: texto descriptivo del contexto del grafo
      - combined_context: contexto combinado para el agente de respuesta
    """
    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "start",
            "input": query
        })

    # ── 1. Búsqueda vectorial ──────────────────────────────────────────────────
    vector_results = semantic_search(client, collection, query, n_results=n_vector_results)

    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "vector_search",
            "results_count": len(vector_results),
            "top_docs": [r["doc_id"] for r in vector_results[:3]],
            "top_scores": [r["score"] for r in vector_results[:3]]
        })

    # ── 2. Expansión por grafo ─────────────────────────────────────────────────
    # Extraer términos clave de la query para buscar en el grafo
    query_terms = _extract_query_terms(query)
    graph_concepts = find_relevant_concepts(graph, query_terms, top_k=n_graph_concepts)

    # Obtener contexto de los conceptos más relevantes del grafo
    graph_context_parts = []
    for concept in graph_concepts[:4]:
        ctx = get_concept_context(graph, concept["node_id"], depth=1)
        if ctx.get("relations"):
            relations_str = "; ".join(ctx["relations"][:5])
            graph_context_parts.append(
                f"[GRAFO] {concept['label']}: {relations_str}"
            )

    graph_context = "\n".join(graph_context_parts) if graph_context_parts else ""

    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "graph_expansion",
            "query_terms": query_terms,
            "concepts_found": len(graph_concepts),
            "top_concepts": [c["label"] for c in graph_concepts[:5]]
        })

    # ── 3. Combinar contexto ───────────────────────────────────────────────────
    vector_texts = [
        f"[DOC: {r['doc_id']} | score={r['score']}]\n{r['text']}"
        for r in vector_results
    ]

    combined_context = "\n\n---\n\n".join(vector_texts)
    if graph_context:
        combined_context = f"CONTEXTO DEL GRAFO DE CONOCIMIENTO:\n{graph_context}\n\n---\n\nCONTEXTO DOCUMENTAL:\n{combined_context}"

    if trace is not None:
        trace.append({
            "agent": AGENT_NAME,
            "action": "complete",
            "combined_context_length": len(combined_context),
            "sources": list({r["doc_id"] for r in vector_results})
        })

    return {
        "vector_results": vector_results,
        "graph_concepts": graph_concepts,
        "graph_context": graph_context,
        "combined_context": combined_context,
        "query_terms": query_terms,
        "sources": list({r["doc_id"] for r in vector_results})
    }


def _extract_query_terms(query: str) -> List[str]:
    """Extrae términos relevantes de la query para búsqueda en el grafo."""
    # Stop words básicas en español
    stop_words = {
        "qué", "que", "cuál", "cual", "cómo", "como", "dónde", "donde",
        "cuándo", "cuando", "por", "para", "con", "sin", "de", "del", "la",
        "el", "los", "las", "un", "una", "unos", "unas", "en", "es", "son",
        "hay", "tiene", "tienen", "debe", "deben", "puede", "pueden", "me",
        "se", "si", "no", "y", "o", "a", "al", "le", "les", "lo", "su",
        "sus", "mi", "mis", "tu", "tus", "este", "esta", "estos", "estas"
    }
    words = query.lower().replace("?", "").replace("¿", "").replace(",", "").split()
    terms = [w for w in words if w not in stop_words and len(w) > 3]
    return terms
