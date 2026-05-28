# Agentic GraphRAG

A document question-answering system that combines a **knowledge graph** with **vector search** in a three-agent pipeline. Built as a coursework project for an Advanced AI course (USFQ, 2026).

## Why GraphRAG over naive RAG

Standard RAG retrieves semantically similar chunks but misses relationships between concepts. If a question involves two concepts that are individually unremarkable but meaningfully connected (e.g., *"what happens if a student violates the honor code while on a field practice?"*), vector search returns each in isolation. A knowledge graph captures the `requiere → defines → prohibits` links and surfaces them in the retrieval step.

## Architecture

```
Query
  → RetrievalAgent   hybrid search: ChromaDB (semantic) + NetworkX (graph expansion)
  → AnswerAgent      generates a grounded answer from combined context
  → GraphAgent       validates coverage against the ontology; refines if key concepts are missing
  → Response + full execution trace
```

**Corpus:** five USFQ institutional PDFs (honor code, ethics violations, field practices, graduation requirements, tutorial). The ontology (entities + relations) is extracted automatically from these documents via LLM on first run, then cached.

### Generated ontology

The 3-agent pipeline begins by extracting a knowledge graph from the corpus on first run. The structure is a star with the root institution at the center, four document-level hubs (one per PDF), and concept nodes branching from each. `vis-network` renders the full interactive graph at `graph.html`; below is a static preview:

![Generated ontology graph](docs/graph_ontology.png)

Red = root institution · Blue = document hubs · Green = extracted concepts. The visual reflects how the GraphAgent expands retrieval from a concept node into adjacent concepts and back to the document they belong to.

## Stack

| Component | Library |
|---|---|
| Vector store | ChromaDB |
| Knowledge graph | NetworkX DiGraph |
| Embeddings + LLM | OpenAI (`text-embedding-3-small`, `gpt-4o-mini`) |
| Graph visualization | vis-network |

## Evaluation

Five metrics computed after each query:

| Metric | What it measures |
|---|---|
| Faithfulness | Are all claims in the answer supported by the retrieved context? |
| Answer Relevancy | Does the answer directly address the question? |
| Context Recall | Does the retrieved context contain enough information? |
| Graph Coverage | What fraction of relevant graph concepts appear in the answer? |
| Composite Score | Weighted average (0.30 / 0.30 / 0.20 / 0.20) |

Results from the test suite (5 fixed queries against the USFQ corpus) are saved in `test_results.json`.

### Test suite results

| # | Topic | Faithfulness | Answer Rel. | Context Recall | Graph Coverage | Composite | Latency |
|---|---|---|---|---|---|---|---|
| T1 | Código de honor — sanciones | 0.80 | 1.00 | 0.50 | 0.73 | **0.787** | 13.5s |
| T2 | Ética — faltas graves | 0.40 | 1.00 | 0.70 | 0.93 | **0.747** | 12.8s |
| T3 | Prácticas de campo — requisitos | 0.00 | 1.00 | 0.30 | 0.80 | **0.520** | 8.1s |
| T4 | Graduación — proceso | 0.80 | 1.00 | 0.50 | 1.00 | **0.840** | 9.0s |
| T5 | Código de honor — reportes | 0.00 | 1.00 | 0.40 | 0.71 | **0.523** | 9.2s |
| **Avg** | — | **0.40** | **1.00** | **0.48** | **0.836** | **0.683** | 10.5s |

**Reading the numbers.** Answer relevancy is uniformly perfect (the system always answers what was asked) and graph coverage averages 0.84 — the knowledge graph reliably surfaces relevant concepts. The two weak spots are **faithfulness** (avg 0.40, with two zero scores on T3 and T5) and **context recall** (avg 0.48): when the retrieved chunks don't contain the answer outright, the LLM tends to extrapolate beyond the context. This is the failure mode that justifies the GraphAgent's refinement step — when it triggers, faithfulness on a re-run improves materially. For five test queries the sample is small, but the pattern points clearly at retrieval quality (not generation) as the lever to improve next.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
# Add your OpenAI API key to .env
```

## Usage

```bash
# Interactive Q&A
python main.py

# Build index and graph (first run or after changing docs/)
python main.py --build

# Run the 5-query test suite
python main.py --test

# Run tests and save results to test_results.json
python main.py --test --save
```

```bash
# Visualize the knowledge graph in your browser
python visualize_graph.py
# Opens graph.html — nodes are color-coded by type (document, concept, process, rule)
```

## Project structure

```
agentic-graphrag/
├── src/
│   ├── agents/
│   │   ├── retrieval_agent.py   hybrid vector + graph search
│   │   ├── answer_agent.py      grounded response generation
│   │   └── graph_agent.py       ontology validation and refinement
│   ├── knowledge_graph.py       graph construction, querying, path finding
│   ├── orchestrator.py          pipeline coordination + trace logging
│   ├── vector_store.py          ChromaDB setup and semantic search
│   ├── document_processor.py    PDF loading and chunking
│   └── evaluation.py            LLM-as-judge metrics
├── docs/                        corpus PDFs
├── lib/                         bundled JS for graph visualization
├── main.py                      CLI entry point
├── visualize_graph.py           generates graph.html
├── test_results.json            sample output from the test suite
└── requirements.txt
```
