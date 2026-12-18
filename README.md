---
title: KG-RAG Assistant
emoji: 🕸️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# 🕸️ Knowledge Graph-based RAG Assistant

An AI web application that answers questions over a document collection by combining a
**knowledge graph** (entities and relationships extracted by an LLM) with **vector search**,
and returns answers with **page-level citations**. It refuses to answer when the documents
don't contain the answer, and asks for clarification when a question is ambiguous.

> **Live demo:** `<your Hugging Face Space URL>`  ·  **Course:** Neural Networks and Deep Learning Lab, Project 17

## Why a knowledge graph?

Plain RAG retrieves the paragraphs that *look most similar* to the question. That fails on
**multi-hop questions** whose answer is spread across documents, for example:

> *"Which co-creator of AlexNet co-founded the organization that introduced GPT?"*

No single paragraph contains the answer. The graph does:
`AlexNet -created_by-> Ilya Sutskever -co_founded-> OpenAI -introduced-> GPT`.
This project builds that graph automatically and compares **vector-only**, **graph-only** and
**hybrid** retrieval on the same test set.

## Features

- Upload PDF / TXT / Markdown documents (admin token protected); re-uploading a file replaces the old version
- Automatic knowledge-graph construction: LLM triple extraction, validation, entity resolution (aliases, fuzzy matching)
- Three retrieval modes: `vector`, `graph`, `hybrid`, and a side-by-side comparison view
- Grounded answers with `[S1]`-style citations that link to document and page
- Status for every answer: `answered`, `not_found` (abstains instead of hallucinating) or `ambiguous` (asks a clarifying question)
- Interactive visualisation of the subgraph used for each answer, plus a graph explorer
- REST API (FastAPI) with automatic docs at `/docs`
- Evaluation scripts: answer accuracy, abstention, document recall, citation precision, latency, triple precision

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion pipeline (offline or on upload)"]
        A[PDF / TXT / MD] --> B[Load + clean text<br/>pypdf]
        B --> C[Chunk<br/>800 chars, 150 overlap]
        C --> D[Embed chunks<br/>all-MiniLM-L6-v2]
        D --> E[(Vector index<br/>NumPy)]
        C --> F[LLM triple extraction<br/>entities + relations, JSON]
        F --> G[Validate + entity resolution<br/>aliases, fuzzy merge]
        G --> H[(Knowledge graph<br/>NetworkX)]
    end
    subgraph Query["Question answering"]
        Q[Question] --> L[Entity linking<br/>string + embedding match]
        L --> H
        H --> N[k-hop neighbourhood<br/>graph facts + source chunks]
        Q --> E
        E --> V[Top-k similar chunks]
        N --> M[Merge + de-duplicate context]
        V --> M
        M --> P[LLM answer generation<br/>cite sources, abstain if absent]
        P --> R[Answer + citations + subgraph]
    end
    UI[Streamlit UI] <-->|HTTP JSON| API[FastAPI backend]
    API --- Query
    API --- Ingestion
```

| Layer | Technology | Licence |
|---|---|---|
| Frontend | Streamlit, pyvis (graph visualisation) | Apache-2.0, BSD |
| Backend | FastAPI, Uvicorn | MIT, BSD |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-dim, CPU) | Apache-2.0 |
| Vector index | NumPy exact cosine search | BSD |
| Knowledge graph | NetworkX `MultiDiGraph`, RapidFuzz | BSD, MIT |
| LLM | Any OpenAI-compatible API; default Groq `llama-3.3-70b-versatile` | Llama 3.3 Community Licence |
| PDF parsing | pypdf | BSD |
| Deployment | Docker on Hugging Face Spaces | — |

**Why these choices?** NumPy exact search is instant for a few thousand chunks and is easy to
inspect (FAISS/Chroma would only matter at much larger scale). NetworkX keeps the graph in a single
JSON file, so the deployment needs no separate database server. The LLM client is provider-agnostic,
so the model can be swapped with an environment variable.

## Project structure

```
app/
  config.py         all settings (env variables)
  llm.py            OpenAI-compatible client, retries, robust JSON parsing
  ingest.py         load PDF/TXT, clean, chunk with overlap
  embeddings.py     sentence-transformers embeddings (normalised)
  vector_store.py   vector index: add / remove / search / save / load
  kg_extract.py     LLM triple-extraction prompt, validation, caching
  graph_store.py    knowledge graph: entity resolution, linking, k-hop retrieval
  knowledge_base.py ties both stores together; ingest / update / delete documents
  retriever.py      vector, graph and hybrid retrieval strategies
  qa.py             answer prompt, citations, abstention
  api.py            FastAPI endpoints
frontend/streamlit_app.py   user interface
scripts/build_index.py      build the knowledge base from a folder
eval/questions.json         36 test questions (single-hop, multi-hop, absent, ambiguous)
eval/run_eval.py            compares the three retrieval modes
eval/triple_quality.py      manual precision check of extracted triples
data/sample_docs/           7 sample documents (history of deep learning)
data/index/                 built index (chunks.json, vectors.npy, graph.json)
tests/                      offline unit + integration tests (fake LLM)
docs/                       step-by-step guide and code explanation
```

## Setup (local)

```bash
git clone <your-repo-url> && cd kg-rag-assistant
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your LLM API key and an admin token in .env

python -m scripts.build_index          # build the knowledge base from data/sample_docs
uvicorn app.api:app --reload --port 8000           # terminal 1: backend  (API docs: localhost:8000/docs)
streamlit run frontend/streamlit_app.py            # terminal 2: UI       (localhost:8501)
```

Use your own documents: `python -m scripts.build_index --docs path/to/folder --fresh`.

Run tests (offline, no API key needed): `pytest -q`

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Status, model, index size |
| GET | `/stats` | Documents, chunks, entity types, top relations, hubs |
| POST | `/query` | `{"question": "...", "mode": "hybrid", "top_k": 4}` → answer, status, sources, graph facts, subgraph |
| GET | `/graph/search?q=` | Find entities by name |
| GET | `/graph/entity?name=&hops=` | Neighbourhood of one entity |
| POST | `/documents` | Upload a file (header `X-Admin-Token`) → background job |
| GET | `/jobs/{id}` | Ingestion progress |
| DELETE | `/documents/{doc_id}` | Remove a document from both indexes |

## Dataset

`data/sample_docs/` contains 7 short documents on the history of deep learning (perceptron to
QLoRA), written for this project from publicly known facts. They contain no personal or confidential
data. They were written so that many facts link across documents, which is needed to test
multi-hop retrieval. The pipeline works on any PDF/TXT/MD collection.

## Evaluation

```bash
python -m eval.run_eval --sleep 1          # ~108 LLM calls (36 questions × 3 modes)
python -m eval.triple_quality sample --n 50    # then label the CSV by hand
python -m eval.triple_quality score eval/results/triples_to_label.csv
```

**Test set (36 questions):** 16 single-hop, 10 multi-hop (answer needs ≥2 linked facts, often from
two documents), 6 absent (answer not in the documents, so the system should say `not_found`),
and 4 ambiguous (several valid readings, so it should ask for clarification).

**Metrics:** answer accuracy (keyword match), status accuracy (answered / not_found / ambiguous),
document recall of retrieval, citation precision, latency, and triple precision (manual).

### Results

> Fill in from `eval/results/<timestamp>_summary.md` after running the evaluation.
> Report the real numbers, including failures.

| Mode | Answer acc. (single-hop) | Answer acc. (multi-hop) | Abstention acc. (absent) | Doc recall | Citation precision | Latency |
|---|---|---|---|---|---|---|
| Vector | | | | | | |
| Graph | | | | | | |
| Hybrid | | | | | | |

Triple precision (50 manually checked triples): ___ %

**Error analysis:** (summarise the failure list from the summary file: e.g. entity-linking misses,
extraction errors, ambiguous questions answered directly.)

## Limitations

- **Extraction errors:** the LLM can miss or invent relations; an incorrect triple can mislead the answer. Mitigations: the prompt forbids outside knowledge, outputs are validated, and every fact keeps its source so the answer cites the original text.
- **Entity resolution is heuristic:** different names for the same thing ("Google Brain" and "Google") stay separate nodes unless the LLM lists them as aliases.
- **Entity linking** relies on names appearing in the question; vague questions fall back to embedding similarity, which can pick the wrong entity.
- **Cost and speed of ingestion:** one LLM call per chunk (results are cached). Large PDFs take minutes.
- **Hallucination** is reduced, not eliminated: always check the cited sources.
- **Stale information:** answers are only as current as the indexed documents. Updating means re-uploading the file, which replaces its chunks and graph edges.
- **Access control** is a single admin token for uploads and deletions; all users can query all documents. There are no per-user permissions.
- **Deployment storage is temporary:** on Hugging Face Spaces, documents uploaded at runtime are lost when the Space restarts. The committed index in `data/index/` is always reloaded.
- Tables, images and scanned PDFs (without a text layer) are not parsed.

## Responsible use

Do not upload confidential or personal documents: their text is sent to the external LLM API
for extraction and answering. API keys are read from environment variables / platform secrets and
are never committed.

## Contribution & AI-assistance disclosure

Individual project by `<your name>` (all design, implementation, evaluation and deployment).
AI coding assistants were used to help write parts of the code and documentation; all code was
reviewed, tested and is understood by the author. `<Edit this to reflect exactly what you used.>`
