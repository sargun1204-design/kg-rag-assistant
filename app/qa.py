"""Stage 5: answer generation with citations and abstention.

The LLM sees numbered sources [S1], [S2]... (text chunks) and graph facts tagged with the
source they came from. It must answer ONLY from these, cite them, and return a status:
  answered   - the sources contain the answer
  not_found  - they don't (we never want a confident made-up answer)
  ambiguous  - the question could mean several things -> ask a clarifying question
"""
import re
import time

from app import config, llm
from app.retriever import retrieve

SYSTEM_PROMPT = """You are a question-answering assistant over a private document collection.
Answer ONLY using the SOURCES and GRAPH FACTS given. Never use outside knowledge.

Rules:
1. If the sources contain the answer, give a concise answer and cite every claim with source labels like [S1] or [S2][S3].
2. Graph facts are hints extracted automatically and may contain errors; prefer the source text when they disagree. Graph facts carry the label of the source they came from, so you can cite that label.
3. For multi-hop questions, chain the facts step by step and cite each step.
4. If the sources do NOT contain the answer, set status to "not_found" and say what is missing. Do not guess.
5. If the question is ambiguous (it could refer to several different entities or meanings found in the sources), set status to "ambiguous" and ask one clarifying question.

Reply with ONLY JSON:
{"status": "answered" | "not_found" | "ambiguous",
 "answer": "text with [S#] citations",
 "citations": ["S1", ...],
 "clarifying_question": "only when ambiguous, else empty"}"""


def build_prompt(question, ctx, kb):
    labels = {}  # chunk_id -> "S#"
    for c in ctx.chunks:
        labels.setdefault(c["chunk_id"], f"S{len(labels) + 1}")
    for f in ctx.facts:  # facts whose chunk text isn't included still get a citable label
        labels.setdefault(f["chunk_id"], f"S{len(labels) + 1}")

    parts = ["SOURCES:"]
    for c in ctx.chunks:
        parts.append(f"[{labels[c['chunk_id']]}] (document: {c['doc_id']}, page {c['page']})\n{c['text']}")
    if ctx.facts:
        parts.append("\nGRAPH FACTS (head -relation-> tail [source]):")
        for f in ctx.facts:
            parts.append(f"- {f['head']} -{f['relation']}-> {f['tail']} [{labels[f['chunk_id']]}]")
    parts.append(f"\nQUESTION: {question}")
    return "\n\n".join(parts), labels


def answer(kb, question, mode="hybrid", top_k=None):
    t0 = time.time()
    question = (question or "").strip()
    if not question:
        raise ValueError("Question is empty")
    ctx = retrieve(kb, question, mode=mode, top_k=top_k)

    if ctx.is_empty():
        result = {"status": "not_found", "answer": "I could not find anything relevant to this question in the documents.",
                  "citations": [], "clarifying_question": ""}
        labels = {}
    else:
        prompt, labels = build_prompt(question, ctx, kb)
        t = time.time()
        result = llm.chat_json([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]) or {}
        ctx.timings["llm_ms"] = round((time.time() - t) * 1000, 1)
        if result.get("status") not in ("answered", "not_found", "ambiguous"):
            result["status"] = "answered" if result.get("answer") else "not_found"
        result.setdefault("answer", "")
        result.setdefault("clarifying_question", "")

    # Map citation labels back to real document locations (and drop any the LLM invented)
    label_to_chunk = {v: k for k, v in labels.items()}
    cited = set(re.findall(r"S\d+", " ".join(result.get("citations", []) or []) + " " + result.get("answer", "")))
    sources = []
    for lab in sorted(cited, key=lambda s: int(s[1:])):
        cid = label_to_chunk.get(lab)
        if not cid:
            continue
        ch = kb.vectors.get(cid) or {}
        sources.append({"label": lab, "chunk_id": cid, "doc_id": ch.get("doc_id"), "page": ch.get("page"), "text": ch.get("text", "")})

    ctx.timings["total_ms"] = round((time.time() - t0) * 1000, 1)
    return {
        "question": question,
        "mode": mode,
        "status": result["status"],
        "answer": result["answer"],
        "clarifying_question": result.get("clarifying_question", ""),
        "sources": sources,
        "retrieved_chunks": [{k: c[k] for k in ("chunk_id", "doc_id", "page", "score", "via", "text")} | {"label": labels.get(c["chunk_id"])} for c in ctx.chunks],
        "graph_facts": [{**f, "label": labels.get(f["chunk_id"])} for f in ctx.facts],
        "linked_entities": [kb.graph.g.nodes[e]["name"] for e in ctx.entities],
        "subgraph": kb.graph.subgraph_json(set(ctx.entities) | {f["head_key"] for f in ctx.facts} | {f["tail_key"] for f in ctx.facts}),
        "timings": ctx.timings,
    }
