"""
vector_store.py
Gestiona el almacenamiento vectorial con ChromaDB para búsqueda semántica.
"""

from typing import List, Dict, Optional
import chromadb
from openai import OpenAI


COLLECTION_NAME = "usfq_documents"
EMBEDDING_MODEL = "text-embedding-3-small"


def get_chroma_client() -> chromadb.ClientAPI:
    """Retorna un cliente ChromaDB en memoria."""
    return chromadb.Client()


def build_vector_store(
    client: OpenAI,
    chroma_client: chromadb.ClientAPI,
    chunks: List[Dict],
    batch_size: int = 100
) -> chromadb.Collection:
    """
    Crea la colección ChromaDB, genera embeddings e indexa todos los chunks.
    """
    # Eliminar colección si ya existe (para reconstrucción limpia)
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = chroma_client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print(f"  Generando embeddings para {len(chunks)} chunks...")

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]
        ids = [c["id"] for c in batch]
        metadatas = [{
            "doc_id": c["doc_id"],
            "filename": c["filename"],
            "tipo": c["tipo"],
            "tema": c["tema"],
            "chunk_index": c["chunk_index"],
        } for c in batch]

        # Generar embeddings con OpenAI
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=texts
        )
        embeddings = [item.embedding for item in response.data]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        print(f"    Indexados {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")

    print(f"  Vector store listo: {collection.count()} documentos indexados")
    return collection


def semantic_search(
    client: OpenAI,
    collection: chromadb.Collection,
    query: str,
    n_results: int = 5,
    filter_doc_id: Optional[str] = None
) -> List[Dict]:
    """
    Búsqueda semántica: convierte la query en embedding y busca los chunks más similares.
    Retorna lista de {text, doc_id, filename, tema, score, chunk_index}.
    """
    # Generar embedding de la query
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query]
    )
    query_embedding = response.data[0].embedding

    # Filtro opcional por documento
    where = {"doc_id": filter_doc_id} if filter_doc_id else None

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
        include=["documents", "metadatas", "distances"]
    )

    output = []
    if results["documents"] and results["documents"][0]:
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            output.append({
                "text": text,
                "doc_id": meta.get("doc_id", ""),
                "filename": meta.get("filename", ""),
                "tema": meta.get("tema", ""),
                "chunk_index": meta.get("chunk_index", 0),
                "score": round(1 - dist, 4),  # convertir distancia coseno a similitud
            })

    return output
