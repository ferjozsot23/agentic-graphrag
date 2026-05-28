"""
knowledge_graph.py
Construye y consulta el grafo de ontología de los documentos institucionales.

Estructura del grafo:
  - Nodos: Documentos, Conceptos, Entidades (personas, procesos, reglas)
  - Aristas: define, requiere, prohíbe, describe, relaciona_con, parte_de
"""

import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import networkx as nx
from openai import OpenAI


GRAPH_CACHE = Path(__file__).parent.parent / "graph_cache.pkl"


def build_graph_from_documents(client: OpenAI, doc_summaries: Dict) -> nx.DiGraph:
    """
    Construye el grafo de conocimiento extrayendo entidades y relaciones
    de cada documento usando el LLM.
    """
    G = nx.DiGraph()

    # 1. Agregar nodo raíz de la institución
    G.add_node("USFQ", type="institucion", label="Universidad San Francisco de Quito")

    # 2. Agregar nodos de documentos
    for doc_id, doc_info in doc_summaries.items():
        G.add_node(doc_id, type="documento", label=doc_info["descripcion"],
                   tema=doc_info["tema"], tipo=doc_info["tipo"])
        G.add_edge("USFQ", doc_id, relation="publica")

    # 3. Extraer entidades y relaciones de cada documento con LLM
    for doc_id, doc_info in doc_summaries.items():
        print(f"  Extrayendo ontología de: {doc_info['filename']}")
        entities, relations = _extract_ontology(client, doc_id, doc_info)

        for entity in entities:
            node_id = f"{doc_id}::{entity['nombre'].lower().replace(' ', '_')}"
            G.add_node(node_id,
                       type=entity.get("tipo", "concepto"),
                       label=entity["nombre"],
                       descripcion=entity.get("descripcion", ""),
                       doc_id=doc_id)
            G.add_edge(doc_id, node_id, relation="contiene")

        for rel in relations:
            src_id = f"{doc_id}::{rel['origen'].lower().replace(' ', '_')}"
            tgt_id = f"{doc_id}::{rel['destino'].lower().replace(' ', '_')}"

            # Crear nodos si no existen
            if not G.has_node(src_id):
                G.add_node(src_id, type="concepto", label=rel["origen"], doc_id=doc_id)
                G.add_edge(doc_id, src_id, relation="contiene")
            if not G.has_node(tgt_id):
                G.add_node(tgt_id, type="concepto", label=rel["destino"], doc_id=doc_id)
                G.add_edge(doc_id, tgt_id, relation="contiene")

            G.add_edge(src_id, tgt_id, relation=rel["relacion"],
                       descripcion=rel.get("descripcion", ""))

    print(f"\n  Grafo construido: {G.number_of_nodes()} nodos, {G.number_of_edges()} aristas")
    return G


def _extract_ontology(client: OpenAI, doc_id: str, doc_info: Dict) -> Tuple[List, List]:
    """
    Usa el LLM para extraer entidades y relaciones del texto del documento.
    Retorna (entities, relations).
    """
    prompt = f"""Analiza el siguiente texto del documento institucional de la USFQ y extrae:

1. ENTIDADES (máximo 15): conceptos clave, procesos, roles, reglas o requisitos.
   Formato: {{"nombre": "...", "tipo": "concepto|proceso|rol|regla|requisito", "descripcion": "..."}}

2. RELACIONES (máximo 20): conexiones entre entidades.
   Formato: {{"origen": "...", "destino": "...", "relacion": "define|requiere|prohibe|permite|describe|parte_de|relaciona_con", "descripcion": "..."}}

Documento: {doc_info['descripcion']}
Texto:
{doc_info['text'][:3000]}

Responde SOLO con JSON válido con esta estructura:
{{"entidades": [...], "relaciones": [...]}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"}
        )
        data = json.loads(response.choices[0].message.content)
        return data.get("entidades", []), data.get("relaciones", [])
    except Exception as e:
        print(f"  [WARN] Error extrayendo ontología de {doc_id}: {e}")
        return [], []


def save_graph(G: nx.DiGraph):
    """Guarda el grafo en disco para no reconstruirlo cada vez."""
    with open(GRAPH_CACHE, "wb") as f:
        pickle.dump(G, f)
    print(f"  Grafo guardado en {GRAPH_CACHE}")


def load_graph() -> Optional[nx.DiGraph]:
    """Carga el grafo desde disco si existe."""
    if GRAPH_CACHE.exists():
        with open(GRAPH_CACHE, "rb") as f:
            return pickle.load(f)
    return None


# ─── Consultas al grafo ────────────────────────────────────────────────────────

def find_relevant_concepts(G: nx.DiGraph, query_terms: List[str], top_k: int = 10) -> List[Dict]:
    """
    Busca nodos del grafo relevantes para los términos de la consulta.
    Retorna lista de {node_id, label, type, doc_id, relevance_score}.
    """
    results = []
    query_lower = [t.lower() for t in query_terms]

    for node_id, data in G.nodes(data=True):
        label = data.get("label", "").lower()
        desc = data.get("descripcion", "").lower()

        score = sum(
            2 if term in label else (1 if term in desc else 0)
            for term in query_lower
        )
        if score > 0:
            results.append({
                "node_id": node_id,
                "label": data.get("label", node_id),
                "type": data.get("type", ""),
                "doc_id": data.get("doc_id", ""),
                "descripcion": data.get("descripcion", ""),
                "score": score
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def get_concept_context(G: nx.DiGraph, node_id: str, depth: int = 2) -> Dict:
    """
    Obtiene el contexto de un nodo: sus vecinos y las relaciones entre ellos.
    """
    if not G.has_node(node_id):
        return {}

    # BFS hasta profundidad `depth`
    subgraph_nodes = {node_id}
    frontier = {node_id}
    for _ in range(depth):
        new_frontier = set()
        for n in frontier:
            new_frontier.update(G.successors(n))
            new_frontier.update(G.predecessors(n))
        subgraph_nodes.update(new_frontier)
        frontier = new_frontier

    sub = G.subgraph(subgraph_nodes)

    relations = []
    for src, tgt, edge_data in sub.edges(data=True):
        src_label = G.nodes[src].get("label", src)
        tgt_label = G.nodes[tgt].get("label", tgt)
        relations.append(f"{src_label} --[{edge_data.get('relation', '?')}]--> {tgt_label}")

    return {
        "node": G.nodes[node_id],
        "relations": relations,
        "num_neighbors": len(subgraph_nodes) - 1
    }


def validate_answer_with_graph(G: nx.DiGraph, answer: str, query_terms: List[str]) -> Dict:
    """
    Valida la respuesta verificando si los conceptos mencionados
    están presentes y conectados en el grafo de ontología.

    Retorna:
      - covered_concepts: conceptos del grafo encontrados en la respuesta
      - missing_concepts: conceptos relevantes no cubiertos en la respuesta
      - graph_score: puntuación de cobertura (0-1)
      - paths: caminos relevantes encontrados en el grafo
    """
    answer_lower = answer.lower()
    relevant_nodes = find_relevant_concepts(G, query_terms, top_k=15)

    covered = []
    missing = []
    for node in relevant_nodes:
        label_lower = node["label"].lower()
        if any(word in answer_lower for word in label_lower.split()):
            covered.append(node["label"])
        else:
            missing.append(node["label"])

    graph_score = len(covered) / max(len(relevant_nodes), 1)

    # Buscar caminos significativos entre los nodos relevantes más importantes
    paths = []
    top_nodes = [n["node_id"] for n in relevant_nodes[:5]]
    for i in range(len(top_nodes)):
        for j in range(i + 1, len(top_nodes)):
            try:
                if nx.has_path(G, top_nodes[i], top_nodes[j]):
                    path = nx.shortest_path(G, top_nodes[i], top_nodes[j])
                    if len(path) <= 4:
                        path_labels = [G.nodes[n].get("label", n) for n in path]
                        paths.append(" → ".join(path_labels))
            except Exception:
                pass

    return {
        "covered_concepts": covered,
        "missing_concepts": missing[:5],
        "graph_score": round(graph_score, 3),
        "paths": paths[:3],
        "total_relevant": len(relevant_nodes)
    }


def get_graph_stats(G: nx.DiGraph) -> Dict:
    """Estadísticas del grafo para reportes."""
    node_types = {}
    for _, data in G.nodes(data=True):
        t = data.get("type", "unknown")
        node_types[t] = node_types.get(t, 0) + 1

    edge_relations = {}
    for _, _, data in G.edges(data=True):
        r = data.get("relation", "unknown")
        edge_relations[r] = edge_relations.get(r, 0) + 1

    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "node_types": node_types,
        "edge_relations": edge_relations,
        "density": round(nx.density(G), 4),
        "is_weakly_connected": nx.is_weakly_connected(G) if G.number_of_nodes() > 0 else False
    }
