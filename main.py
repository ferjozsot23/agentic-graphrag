"""
main.py
Punto de entrada del sistema Agentic GraphRAG.

Uso:
  python main.py                  # Modo interactivo
  python main.py --build          # Solo construir índice y grafo
  python main.py --test           # Ejecutar suite de pruebas
  python main.py --test --save    # Pruebas + guardar resultados en JSON
"""

import os
import sys
import json
import argparse
from pathlib import Path
from openai import OpenAI

# ─── Configuración ─────────────────────────────────────────────────────────────
API_KEY = os.environ.get("OPENAI_API_KEY")
if not API_KEY:
    raise ValueError("OPENAI_API_KEY not set. Copy .env.example to .env and add your key.")

# Agregar el directorio raíz al path para los imports
sys.path.insert(0, str(Path(__file__).parent))

from src.document_processor import load_all_documents, get_doc_summaries
from src.vector_store import get_chroma_client, build_vector_store
from src.knowledge_graph import (
    build_graph_from_documents, save_graph, load_graph, get_graph_stats
)
from src.orchestrator import run_pipeline, format_result, format_trace
from src.evaluation import compute_all_metrics, print_metrics


# ─── Suite de pruebas ──────────────────────────────────────────────────────────
TEST_QUERIES = [
    {
        "id": "T1",
        "query": "¿Cuáles son las consecuencias de cometer una falta al código de honor?",
        "tema": "codigo_honor",
        "descripcion": "Pregunta sobre sanciones por faltas al código de honor"
    },
    {
        "id": "T2",
        "query": "¿Qué comportamientos se consideran faltas graves a la ética en la USFQ?",
        "tema": "etica_comportamiento",
        "descripcion": "Pregunta sobre tipos de faltas éticas graves"
    },
    {
        "id": "T3",
        "query": "¿Cuáles son los requisitos para participar en prácticas de campo?",
        "tema": "practicas_campo",
        "descripcion": "Pregunta sobre requisitos para prácticas de campo"
    },
    {
        "id": "T4",
        "query": "¿Cuál es el proceso para graduarse en la USFQ y qué documentos se requieren?",
        "tema": "graduacion",
        "descripcion": "Pregunta sobre el proceso de graduación"
    },
    {
        "id": "T5",
        "query": "¿Cómo se reporta una violación al código de honor y quién la investiga?",
        "tema": "sistema_codigo_honor",
        "descripcion": "Pregunta sobre el proceso de reporte e investigación"
    },
]


def setup_system(client: OpenAI, force_rebuild: bool = False):
    """
    Inicializa el vector store y el grafo de conocimiento.
    Usa caché si existe (para no reconstruir en cada ejecución).
    """
    print("\n🔧 INICIALIZANDO SISTEMA AGENTIC GRAPHRAG")
    print("=" * 50)

    # ── Cargar documentos ──────────────────────────────────────────────────────
    print("\n[1/3] Cargando y procesando documentos...")
    chunks = load_all_documents()

    # ── Construir vector store ─────────────────────────────────────────────────
    print("\n[2/3] Construyendo vector store (ChromaDB)...")
    chroma_client = get_chroma_client()
    collection = build_vector_store(client, chroma_client, chunks)

    # ── Construir grafo de conocimiento ───────────────────────────────────────
    print("\n[3/3] Construyendo grafo de ontología...")
    graph = load_graph() if not force_rebuild else None

    if graph is None:
        print("  Extrayendo ontología de los documentos con LLM...")
        doc_summaries = get_doc_summaries()
        graph = build_graph_from_documents(client, doc_summaries)
        save_graph(graph)
    else:
        print("  Grafo cargado desde caché.")
        stats = get_graph_stats(graph)
        print(f"  Estadísticas: {stats['total_nodes']} nodos, {stats['total_edges']} aristas")

    print("\n✅ Sistema listo!\n")
    return collection, graph


def run_test_suite(client: OpenAI, collection, graph, save_results: bool = False):
    """Ejecuta la suite de pruebas y muestra los resultados."""
    print("\n🧪 EJECUTANDO SUITE DE PRUEBAS")
    print("=" * 60)

    all_results = []
    all_metrics = []

    for test in TEST_QUERIES:
        print(f"\n[{test['id']}] {test['descripcion']}")
        print(f"     Tema: {test['tema']}")

        result = run_pipeline(client, collection, graph, test["query"], verbose=True)
        metrics = compute_all_metrics(client, result)

        print(format_result(result))
        print_metrics(metrics)

        all_results.append({
            "test": test,
            "result": {k: v for k, v in result.items() if k != "trace"},
            "metrics": metrics
        })
        all_metrics.append(metrics)

    # ── Resumen global ─────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("📈 RESUMEN GLOBAL DE MÉTRICAS")
    print("=" * 60)
    avg = lambda key: sum(m[key] for m in all_metrics) / len(all_metrics)
    print(f"  Faithfulness promedio       : {avg('faithfulness'):.1%}")
    print(f"  Answer Relevancy promedio   : {avg('answer_relevancy'):.1%}")
    print(f"  Context Recall promedio     : {avg('context_recall'):.1%}")
    print(f"  Graph Coverage promedio     : {avg('graph_coverage'):.1%}")
    print(f"  Score Compuesto promedio    : {avg('composite_score'):.1%}")
    print(f"  Latencia promedio           : {avg('latency_seconds'):.2f}s")
    print(f"  Tokens totales usados       : {sum(m['tokens_used'] for m in all_metrics)}")
    refined_count = sum(1 for m in all_metrics if m["was_refined"])
    print(f"  Respuestas refinadas        : {refined_count}/{len(all_metrics)}")
    print("=" * 60)

    if save_results:
        output_path = Path(__file__).parent / "test_results.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({"tests": all_results, "summary": {
                "faithfulness": avg('faithfulness'),
                "answer_relevancy": avg('answer_relevancy'),
                "context_recall": avg('context_recall'),
                "graph_coverage": avg('graph_coverage'),
                "composite_score": avg('composite_score'),
            }}, f, ensure_ascii=False, indent=2)
        print(f"\n  Resultados guardados en: {output_path}")

    return all_results


def interactive_mode(client: OpenAI, collection, graph):
    """Modo interactivo de preguntas y respuestas."""
    print("\n💬 MODO INTERACTIVO — Agentic GraphRAG USFQ")
    print("   Escribe tu pregunta o 'salir' para terminar.\n")

    while True:
        try:
            query = input("📌 Pregunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n¡Hasta luego!")
            break

        if not query:
            continue
        if query.lower() in ("salir", "exit", "quit"):
            print("¡Hasta luego!")
            break

        result = run_pipeline(client, collection, graph, query, verbose=True)
        print(format_result(result))
        metrics = compute_all_metrics(client, result)
        print_metrics(metrics)

        show_trace = input("\n¿Ver trazabilidad completa? (s/N): ").strip().lower()
        if show_trace == "s":
            print(format_trace(result["trace"]))
        print()


def main():
    parser = argparse.ArgumentParser(description="Agentic GraphRAG - USFQ")
    parser.add_argument("--build", action="store_true", help="Reconstruir índice y grafo")
    parser.add_argument("--test", action="store_true", help="Ejecutar suite de pruebas")
    parser.add_argument("--save", action="store_true", help="Guardar resultados en JSON")
    args = parser.parse_args()

    client = OpenAI(api_key=API_KEY)

    collection, graph = setup_system(client, force_rebuild=args.build)

    if args.test:
        run_test_suite(client, collection, graph, save_results=args.save)
    else:
        interactive_mode(client, collection, graph)


if __name__ == "__main__":
    main()
