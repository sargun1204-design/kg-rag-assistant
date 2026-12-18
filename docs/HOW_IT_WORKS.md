# How the project works (read this before the viva)

## 1. The big picture in one paragraph

Documents are cut into chunks. Each chunk goes two ways: (a) it is turned into a 384-number
vector by a neural network (MiniLM) and stored in a matrix, and (b) it is sent to an LLM that
lists the entities and relationships it states, which are merged into one graph. When a question
arrives, we find the entities it mentions, walk the graph around them to collect facts, and also
find the chunks whose vectors are most similar to the question's vector. All of that goes to the LLM
as numbered sources, and it must answer only from them, cite them, or say "not found".

## 2. Follow one question through the code

Question: *"Which organization developed the architecture that BERT is based on?"*

| Step | File / function | What happens |
|---|---|---|
| 1 | `frontend/streamlit_app.py` | The UI sends `POST /query {"question": ..., "mode": "hybrid"}` to the backend |
| 2 | `app/api.py → query()` | Pydantic validates the input (length 3–1000, valid mode), then calls `answer()` |
| 3 | `app/retriever.py → retrieve()` | **Vector part:** `VectorStore.search()` embeds the question and takes a dot product with every chunk vector, returning the top 4 |
| 4 | `app/graph_store.py → link_entities()` | The question is normalised and matched against node names and aliases → finds `bert` |
| 5 | `GraphStore.neighbourhood()` | Breadth-first search 2 hops out: hop 1 `BERT -based_on-> Transformer`, hop 2 `Transformer -introduced_by-> Google Brain` … each fact remembers the chunk it came from |
| 6 | `retriever.graph_chunks()` | Scores chunks by how many facts they support (1-hop facts count more) and adds the best ones that vector search missed, here the Transformer document |
| 7 | `app/qa.py → build_prompt()` | Numbers every chunk `[S1]…[S6]`, lists graph facts with their source label |
| 8 | `llm.chat_json()` | The LLM returns `{"status": "answered", "answer": "BERT is based on the Transformer [S2], which was introduced by Google Brain and Google Research [S4].", ...}` |
| 9 | `qa.answer()` | Maps `S2`, `S4` back to real document and page; drops any label the LLM invented; returns facts and subgraph for display |
| 10 | UI | Shows the answer, the cited passages and the subgraph picture |

Vector search alone usually only finds the BERT paragraph (it is most similar to the question),
which doesn't say who made the Transformer. The graph adds the second hop. This is the reason the project exists.

## 3. Each file in one or two lines

- **config.py**: every tunable number and path, read from environment variables, so secrets never live in the code.
- **llm.py**: one function to call any OpenAI-compatible API, with retries on rate limits and a parser that extracts JSON even if the model wraps it in text.
- **ingest.py**: reads PDF pages (pypdf) or text files, fixes PDF hyphenation and whitespace, then packs sentences into ~800-character chunks with 150 characters of overlap. Chunk IDs look like `file.txt::p3::c1` (file, page, chunk number) for citations.
- **embeddings.py**: MiniLM sentence-transformer; vectors are normalised to length 1 so cosine similarity = dot product.
- **vector_store.py**: a NumPy matrix of chunk vectors; search is one matrix multiplication plus argsort. Can remove all chunks of one document.
- **kg_extract.py**: the extraction prompt. `_clean()` validates the output (allowed types, non-empty names, no self-loops, snake_case relations), so a bad LLM reply can't break the graph. Results are cached by a hash of the chunk text.
- **graph_store.py**: the graph. `canonical_key()` normalises names ("The Transformer" becomes "transformer"); aliases map "LSTM" to "long short-term memory"; a fuzzy ratio of 93 or more merges near-identical spellings. It is a `MultiDiGraph` because two entities can have several relations. Every edge stores its source chunk.
- **knowledge_base.py**: runs the whole ingestion. Re-ingesting a file with the same name first deletes its old chunks and edges (document update). The slow LLM part runs outside the lock so queries keep working.
- **retriever.py**: the three modes (`vector`, `graph`, `hybrid`) so they can be compared fairly with the same LLM and prompt.
- **qa.py**: the answer prompt with its three statuses (answered / not_found / ambiguous). If retrieval finds nothing, it says not_found without calling the LLM.
- **api.py**: FastAPI endpoints. Uploads need the `X-Admin-Token` header, are size- and type-checked, and are processed in a background thread with a progress endpoint.
- **streamlit_app.py**: UI with three tabs (Ask, Explore graph, Documents). Graph drawing uses pyvis; labels are sanitised before going into HTML.
- **eval/run_eval.py**: runs every test question in every mode and computes the metrics; writes a CSV and a Markdown summary with the failures listed.
- **tests/**: run without internet: a fake LLM and a hashing embedder replace the real ones, so the pipeline logic (chunking, graph merge, update/delete, API, access control) is tested on its own.

## 4. Key design decisions (be ready to justify)

| Decision | Reason | Alternative |
|---|---|---|
| RAG + graph instead of fine-tuning | Knowledge changes with the documents; fine-tuning bakes facts into weights and can't cite sources | Fine-tune (rejected: no citations, retrain for every update) |
| LLM for triple extraction | Works on any domain with no labelled data | spaCy NER + dependency rules (cheaper but misses most relations) |
| Chunk 800 chars / 150 overlap | Big enough to hold a full fact with context, small enough to be precise; overlap keeps facts that cross a boundary | Smaller chunks raise precision but lose context |
| MiniLM embeddings | Small (about 90 MB), fast on CPU, good quality, Apache-2.0 | Larger models (e.g. bge-base) are more accurate but slower |
| NumPy exact search | Exact and instant for thousands of chunks; nothing to configure | FAISS / Chroma for millions of chunks |
| NetworkX graph in JSON | No database server needed, so easy deployment | Neo4j (Cypher queries, scales, but adds a hosted service) |
| 2 hops | Enough for most multi-hop questions; 3 hops brings in many irrelevant facts | Tune `GRAPH_HOPS` and compare in evaluation |
| JSON output with status | Lets the program detect abstention and ambiguity and evaluate them automatically | Free text (cannot be scored reliably) |
| temperature 0 | Reproducible extraction and answers | Higher temperature gives varied but less faithful output |

## 5. Likely viva questions, with answers

**Q: What is RAG?** Retrieval-Augmented Generation: retrieve relevant text from your documents and give it to the LLM with the question, so the answer is grounded in sources instead of the model's memory.

**Q: What does the knowledge graph add over normal RAG?** Explicit links between entities across documents. Vector search finds text that *looks like* the question; the graph can *follow relationships* step by step, which is needed for multi-hop questions. Show the compare view on m01/m02.

**Q: How are embeddings created and compared?** A transformer encoder (MiniLM, 6 layers) maps text to a 384-dimensional vector; similar meanings give vectors pointing in similar directions. We normalise them and use the dot product (cosine similarity).

**Q: How do you stop hallucinations?** (1) The prompt allows only the given sources; (2) every claim must cite a source label, and invented labels are dropped; (3) if retrieval returns nothing, the LLM is never called; (4) the `not_found` status, which is tested with the absent questions; (5) graph facts carry their source text, so they can be checked. It reduces hallucination but doesn't eliminate it.

**Q: How do you handle the same entity with different names?** Normalisation, aliases from the LLM (e.g. "LSTM"), parenthetical acronyms, and fuzzy string matching. Limitation: "Google Brain" vs "Google" stay separate.

**Q: How does the system find entities in the question?** Whole-word string match against all node names and aliases (longest first). If nothing matches, it embeds 1–3-word phrases from the question and picks nodes with cosine similarity of 0.55 or more.

**Q: What happens when a document is updated?** Uploading the same file name removes its chunks from the vector index and its edges from the graph, deletes entities left with no mentions, then ingests the new version.

**Q: How did you evaluate?** 36 questions across 4 types, every mode, the same LLM. Metrics: keyword-based answer accuracy, status accuracy (abstention and ambiguity), document recall of retrieval, citation precision, latency, plus manual precision of 50 triples. *(Quote your real numbers.)*

**Q: Why might graph-only mode do worse than vector on some questions?** If entity linking fails (no entity name in the question) or extraction missed the relation, the graph returns nothing. That's why hybrid is the default.

**Q: What is the complexity of retrieval?** Vector: O(N·d) for N chunks (one matrix-vector product). Graph: proportional to the number of edges within 2 hops, capped at 30 facts.

**Q: What are the limitations?** See the README list: extraction errors, heuristic entity resolution, cost of ingestion, single admin token for access control, temporary storage on the free host, no table or image parsing.

**Q: How would you scale it?** Neo4j for the graph, FAISS/Qdrant for vectors, a job queue for ingestion, per-user document permissions, a reranker, and a cheaper model for extraction.

**Q: What would you improve next?** Add a cross-encoder reranker; let the LLM write graph queries for questions like "how many…"; community summaries (GraphRAG-style) for global questions; better entity resolution using embeddings.

## 6. Things to do yourself so you truly understand it

1. Put a `print(ctx.facts)` in `qa.answer()` and ask a multi-hop question, then read the facts.
2. Change `GRAPH_HOPS` to 1 in `.env`, restart, and ask m01 again. What changes?
3. Ask an absent question ("Who created AlphaGo?") and look at which chunks were retrieved and why the LLM still said not_found.
4. Open `data/index/graph.json` and find the BERT node and its edges.
5. Edit the extraction prompt (e.g. add a relation name), rebuild with `--fresh`, and compare the stats.
