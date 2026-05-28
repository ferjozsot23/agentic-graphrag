"""
document_processor.py
Extrae texto de los PDFs institucionales y los divide en chunks para RAG.
"""

import os
from pathlib import Path
from typing import List, Dict
from pypdf import PdfReader


# Directorio con los documentos institucionales
DOCS_DIR = Path(__file__).parent.parent.parent / "Taller 02"

# Metadatos de cada documento (para el grafo de ontología)
DOC_METADATA = {
    "Código de honor y convivencia.pdf": {
        "id": "codigo_honor",
        "tipo": "reglamento",
        "tema": "codigo_de_honor",
        "descripcion": "Código de honor y convivencia de la USFQ"
    },
    "Ejemplos faltas a la ética del comportamiento.pdf": {
        "id": "ejemplos_faltas",
        "tipo": "guia",
        "tema": "etica_comportamiento",
        "descripcion": "Ejemplos de faltas a la ética del comportamiento en la USFQ"
    },
    "Instructivo de Prácticas de Campo USFQ.pdf": {
        "id": "practicas_campo",
        "tipo": "instructivo",
        "tema": "practicas_campo",
        "descripcion": "Instructivo para prácticas de campo de la USFQ"
    },
    "Instructivo graduación 202410.pdf": {
        "id": "graduacion",
        "tipo": "instructivo",
        "tema": "graduacion",
        "descripcion": "Instructivo del proceso de graduación USFQ 202410"
    },
    "Tutorial Sistema Código Honor y Convivencia USFQ.pdf": {
        "id": "tutorial_codigo",
        "tipo": "tutorial",
        "tema": "sistema_codigo_honor",
        "descripcion": "Tutorial del sistema de Código de Honor y Convivencia USFQ"
    },
}


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extrae todo el texto de un PDF."""
    reader = PdfReader(str(pdf_path))
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def split_into_chunks(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    """Divide el texto en chunks con overlap para mejor contexto."""
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if len(chunk.strip()) > 50:  # ignorar chunks demasiado pequeños
            chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def load_all_documents() -> List[Dict]:
    """
    Carga todos los PDFs y retorna lista de chunks con metadatos.
    Cada elemento: {id, text, doc_id, filename, tipo, tema, chunk_index}
    """
    all_chunks = []

    for filename, meta in DOC_METADATA.items():
        pdf_path = DOCS_DIR / filename
        if not pdf_path.exists():
            print(f"  [WARN] No encontrado: {filename}")
            continue

        print(f"  Procesando: {filename}")
        text = extract_text_from_pdf(pdf_path)
        chunks = split_into_chunks(text)

        for i, chunk_text in enumerate(chunks):
            chunk_id = f"{meta['id']}_chunk_{i}"
            all_chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "doc_id": meta["id"],
                "filename": filename,
                "tipo": meta["tipo"],
                "tema": meta["tema"],
                "descripcion": meta["descripcion"],
                "chunk_index": i,
                "total_chunks": len(chunks),
            })

        print(f"    -> {len(chunks)} chunks generados")

    print(f"\n  Total: {len(all_chunks)} chunks de {len(DOC_METADATA)} documentos\n")
    return all_chunks


def get_doc_summaries() -> Dict[str, str]:
    """Retorna resumen del texto completo de cada documento (para construir el grafo)."""
    summaries = {}
    for filename, meta in DOC_METADATA.items():
        pdf_path = DOCS_DIR / filename
        if not pdf_path.exists():
            continue
        text = extract_text_from_pdf(pdf_path)
        # Usamos los primeros 3000 caracteres como representación del documento
        summaries[meta["id"]] = {
            "text": text[:4000],
            "full_text": text,
            "filename": filename,
            **meta
        }
    return summaries
