"""FastAPI backend.  Run:  uvicorn app.api:app --reload --port 8000
Interactive API docs are generated automatically at  http://localhost:8000/docs

Endpoints
  GET    /health                 liveness + whether an LLM key is configured
  GET    /stats                  documents, chunk count, graph statistics
  POST   /query                  ask a question  {question, mode, top_k}
  GET    /graph/search?q=        find entities by name (autocomplete)
  GET    /graph/entity?name=     an entity's neighbourhood as nodes/edges
  POST   /documents              upload a PDF/TXT/MD (needs X-Admin-Token) -> background job
  GET    /jobs/{job_id}          progress of an ingestion job
  DELETE /documents/{doc_id}     remove a document from both indexes (needs X-Admin-Token)
"""
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app import config
from app.graph_store import canonical_key
from app.ingest import SUPPORTED
from app.knowledge_base import KnowledgeBase
from app.qa import answer
from app.retriever import MODES

app = FastAPI(title="Knowledge Graph RAG Assistant", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

kb = KnowledgeBase().load()
jobs = {}  # job_id -> status dict


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    mode: str = Field("hybrid", description="vector | graph | hybrid")
    top_k: int = Field(config.TOP_K, ge=1, le=10)


def check_admin(token):
    if not config.ADMIN_TOKEN:
        raise HTTPException(403, "Uploads are disabled: ADMIN_TOKEN is not configured on the server.")
    if token != config.ADMIN_TOKEN:
        raise HTTPException(401, "Invalid admin token.")


@app.get("/health")
def health():
    cfg = config.llm_settings()
    return {"status": "ok", "llm_configured": bool(cfg["api_key"]), "model": cfg["model"],
            "chunks": len(kb.vectors.chunks), "entities": kb.graph.g.number_of_nodes()}


@app.get("/stats")
def stats():
    return kb.stats()


@app.post("/query")
def query(req: QueryRequest):
    if req.mode not in MODES:
        raise HTTPException(422, f"mode must be one of {MODES}")
    if not kb.vectors.chunks:
        raise HTTPException(409, "The knowledge base is empty. Ingest documents first.")
    try:
        return answer(kb, req.question, mode=req.mode, top_k=req.top_k)
    except RuntimeError as e:          # e.g. missing API key
        raise HTTPException(503, str(e))
    except Exception as e:
        raise HTTPException(502, f"Answer generation failed: {type(e).__name__}: {e}")


@app.get("/graph/search")
def graph_search(q: str = "", limit: int = 20):
    key = canonical_key(q)
    out = []
    for n, d in kb.graph.g.nodes(data=True):
        if not key or key in n or any(key in canonical_key(a) for a in d.get("aliases", [])):
            out.append({"key": n, "name": d["name"], "type": d.get("type"), "degree": kb.graph.g.degree(n)})
    out.sort(key=lambda x: -x["degree"])
    return out[:limit]


@app.get("/graph/entity")
def graph_entity(name: str, hops: int = 1):
    key = kb.graph.resolve(name, create=False)
    if not key:
        raise HTTPException(404, f"Entity '{name}' not found")
    facts = kb.graph.neighbourhood([key], hops=min(max(hops, 1), 2), max_facts=60)
    keys = {key} | {f["head_key"] for f in facts} | {f["tail_key"] for f in facts}
    node = kb.graph.g.nodes[key]
    return {"entity": node["name"], "type": node.get("type"), "aliases": node.get("aliases", []),
            "mentioned_in": node.get("chunks", []), "facts": facts, "subgraph": kb.graph.subgraph_json(keys)}


def _run_ingest(job_id, path, doc_id, tmpdir):
    def progress(done, total):
        jobs[job_id].update(progress=done, total=total)
    try:
        jobs[job_id]["state"] = "running"
        jobs[job_id]["result"] = kb.ingest_file(path, doc_id=doc_id, progress=progress)
        jobs[job_id]["state"] = "done"
    except Exception as e:
        jobs[job_id].update(state="failed", error=f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


@app.post("/documents")
async def upload(file: UploadFile = File(...), x_admin_token: str = Header(default="")):
    check_admin(x_admin_token)
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(415, f"Unsupported file type. Allowed: {sorted(SUPPORTED)}")
    data = await file.read()
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File larger than {config.MAX_UPLOAD_MB} MB")
    if not data.strip():
        raise HTTPException(400, "File is empty")
    tmpdir = tempfile.mkdtemp()
    path = Path(tmpdir) / name
    path.write_bytes(data)
    job_id = uuid.uuid4().hex[:8]
    jobs[job_id] = {"job_id": job_id, "doc_id": name, "state": "queued", "progress": 0, "total": None}
    threading.Thread(target=_run_ingest, args=(job_id, path, name, tmpdir), daemon=True).start()
    return jobs[job_id]


@app.get("/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[job_id]


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str, x_admin_token: str = Header(default="")):
    check_admin(x_admin_token)
    if doc_id not in kb.vectors.documents():
        raise HTTPException(404, "Document not found")
    return kb.remove_document(doc_id)
