"""
evaluation.py
Métricas de evaluación del sistema Agentic GraphRAG.

Métricas implementadas:
  1. Faithfulness       - ¿La respuesta está soportada por el contexto?
  2. Answer Relevancy   - ¿La respuesta es relevante para la pregunta?
  3. Context Recall     - ¿El contexto recuperado cubre la respuesta esperada?
  4. Graph Coverage     - ¿Cuántos conceptos del grafo están cubiertos?
  5. Latency            - Tiempo de respuesta en segundos
"""

import json
from typing import Dict, List
from openai import OpenAI


def evaluate_faithfulness(client: OpenAI, answer: str, context: str) -> float:
    """
    Evalúa si la respuesta está soportada por el contexto recuperado.
    El LLM actúa como juez: identifica afirmaciones en la respuesta
    y verifica si están respaldadas en el contexto.
    Score: 0.0 (nada soportado) a 1.0 (todo soportado)
    """
    prompt = f"""Evalúa si la siguiente RESPUESTA está soportada por el CONTEXTO provisto.

CONTEXTO:
{context[:2000]}

RESPUESTA A EVALUAR:
{answer}

Identifica cada afirmación en la respuesta y verifica si está respaldada en el contexto.
Responde SOLO con JSON:
{{"afirmaciones_total": <n>, "afirmaciones_soportadas": <n>, "score": <0.0-1.0>, "razon": "<breve explicacion>"}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        return float(data.get("score", 0.0))
    except Exception:
        return 0.0


def evaluate_answer_relevancy(client: OpenAI, query: str, answer: str) -> float:
    """
    Evalúa si la respuesta es relevante y completa respecto a la pregunta.
    Score: 0.0 a 1.0
    """
    prompt = f"""Evalúa qué tan relevante y completa es la RESPUESTA para la PREGUNTA.

PREGUNTA: {query}
RESPUESTA: {answer}

Considera:
- ¿La respuesta aborda directamente la pregunta?
- ¿Es completa o parcial?
- ¿Hay información innecesaria o fuera de tema?

Responde SOLO con JSON:
{{"score": <0.0-1.0>, "es_completa": <true/false>, "razon": "<breve explicacion>"}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        return float(data.get("score", 0.0))
    except Exception:
        return 0.0


def evaluate_context_recall(
    client: OpenAI,
    query: str,
    retrieved_chunks: List[Dict],
    answer: str
) -> float:
    """
    Evalúa si el contexto recuperado contiene la información necesaria
    para responder la pregunta correctamente.
    Score: 0.0 a 1.0
    """
    context_preview = "\n---\n".join([c["text"][:300] for c in retrieved_chunks[:3]])

    prompt = f"""Evalúa si el CONTEXTO recuperado contiene la información suficiente para responder la PREGUNTA.

PREGUNTA: {query}
CONTEXTO RECUPERADO (primeros 3 chunks):
{context_preview}

¿El contexto contiene la información necesaria para dar una respuesta correcta y completa?

Responde SOLO con JSON:
{{"score": <0.0-1.0>, "info_suficiente": <true/false>, "razon": "<breve explicacion>"}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        return float(data.get("score", 0.0))
    except Exception:
        return 0.0


def compute_all_metrics(
    client: OpenAI,
    result: Dict
) -> Dict:
    """
    Calcula todas las métricas para un resultado del pipeline.
    Retorna diccionario con todas las métricas.
    """
    context = "\n\n".join([r["text"] for r in result.get("vector_results", [])])

    faithfulness = evaluate_faithfulness(client, result["answer"], context)
    relevancy = evaluate_answer_relevancy(client, result["query"], result["answer"])
    recall = evaluate_context_recall(client, result["query"], result.get("vector_results", []), result["answer"])
    graph_coverage = result.get("graph_score", 0.0)

    # Score compuesto (promedio ponderado)
    composite = round(
        0.30 * faithfulness +
        0.30 * relevancy +
        0.20 * recall +
        0.20 * graph_coverage,
        3
    )

    return {
        "faithfulness": round(faithfulness, 3),
        "answer_relevancy": round(relevancy, 3),
        "context_recall": round(recall, 3),
        "graph_coverage": round(graph_coverage, 3),
        "composite_score": composite,
        "latency_seconds": result.get("elapsed_seconds", 0),
        "tokens_used": result.get("tokens_used", 0),
        "was_refined": result.get("was_refined", False)
    }


def print_metrics(metrics: Dict):
    """Imprime las métricas de forma legible."""
    print("\n📊 MÉTRICAS DE EVALUACIÓN:")
    print(f"  Faithfulness       : {metrics['faithfulness']:.1%}")
    print(f"  Answer Relevancy   : {metrics['answer_relevancy']:.1%}")
    print(f"  Context Recall     : {metrics['context_recall']:.1%}")
    print(f"  Graph Coverage     : {metrics['graph_coverage']:.1%}")
    print(f"  ─────────────────────────────")
    print(f"  Score Compuesto    : {metrics['composite_score']:.1%}")
    print(f"  Latencia           : {metrics['latency_seconds']}s")
    print(f"  Tokens usados      : {metrics['tokens_used']}")
    print(f"  Respuesta refinada : {'Sí' if metrics['was_refined'] else 'No'}")
