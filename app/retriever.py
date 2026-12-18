"""Stage 4: retrieval. Three interchangeable strategies so they can be compared in evaluation.

  vector  : classic RAG  -> top-k chunks by embedding similarity
  graph   : graph RAG    -> entities in the question -> k-hop facts -> chunks those facts came from
  hybrid  : both         -> graph facts + vector chunks + graph-supporting chunks (de-duplicated)

Why hybrid?  Vector search is good at "find the paragraph that looks like the question".
The graph is good at multi-hop questions ("Which organisation built the architecture that
BERT is based on?") where the answer is spread across different documents, because it
follows explicit links  BERT -based_on-> Transformer -developed_at-> Google.
"""
import time
from collections import Counter
from dataclasses import dataclass, field

from app import config

MODES = ("vector", "graph", "hybrid")


@dataclass
class RetrievedContext:
    mode: str
    chunks: list = field(default_factory=list)   # dicts with chunk_id, doc_id, page, text, score, via
    facts: list = field(default_factory=list)    # dicts with head, relation, tail, chunk_id, hop
    entities: list = field(default_factory=list) # linked node keys
    timings: dict = field(default_factory=dict)

    def is_empty(self):
        return not self.chunks and not self.facts


def graph_chunks(kb, facts, entities, limit):
    """Pick the chunks that support the most (and closest) graph facts."""
    score = Counter()
    for f in facts:
        score[f["chunk_id"]] += 2.0 / f["hop"]           # 1-hop facts weigh more
    for e in entities:
        for cid in kb.graph.g.nodes[e]["chunks"]:
            score[cid] += 0.5                              # chunks that mention the entity
    out = []
    for cid, s in score.most_common(limit):
        c = kb.vectors.get(cid)
        if c:
            out.append({**c, "score": round(s, 2), "via": "graph"})
    return out


def retrieve(kb, question, mode="hybrid", top_k=None):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    top_k = top_k or config.TOP_K
    ctx = RetrievedContext(mode=mode)
    with kb.lock:
        if mode in ("vector", "hybrid"):
            t = time.time()
            ctx.chunks = [{**c, "via": "vector"} for c in kb.vectors.search(question, k=top_k)]
            ctx.timings["vector_ms"] = round((time.time() - t) * 1000, 1)

        if mode in ("graph", "hybrid"):
            t = time.time()
            ctx.entities = kb.graph.link_entities(question)
            if ctx.entities:
                ctx.facts = kb.graph.neighbourhood(ctx.entities)
                limit = config.MAX_GRAPH_CHUNKS if mode == "hybrid" else top_k
                have = {c["chunk_id"] for c in ctx.chunks}
                for c in graph_chunks(kb, ctx.facts, ctx.entities, limit + len(have)):
                    if c["chunk_id"] not in have and limit > 0:
                        ctx.chunks.append(c)
                        have.add(c["chunk_id"])
                        limit -= 1
            ctx.timings["graph_ms"] = round((time.time() - t) * 1000, 1)
    return ctx
