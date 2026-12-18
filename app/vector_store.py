"""Stage 3a: a small vector index.

For a few thousand chunks, a NumPy matrix + dot product is exact, fast (milliseconds) and
easy to explain. (ChromaDB/FAISS do the same thing with approximate search for millions
of vectors; swapping them in only changes this file.)

Saved to disk as:  index/vectors.npy  +  index/chunks.json
"""
import json

import numpy as np

from app import config
from app.embeddings import embed


class VectorStore:
    def __init__(self):
        self.chunks = []      # list[dict]: chunk_id, doc_id, page, text
        self.vectors = None   # np.ndarray (n, dim)

    # ---------- build / update ----------
    def add(self, chunks):
        if not chunks:
            return
        new_vecs = embed([c["text"] for c in chunks])
        self.chunks.extend(chunks)
        self.vectors = new_vecs if self.vectors is None or len(self.vectors) == 0 else np.vstack([self.vectors, new_vecs])

    def remove_document(self, doc_id):
        keep = [i for i, c in enumerate(self.chunks) if c["doc_id"] != doc_id]
        removed = len(self.chunks) - len(keep)
        self.chunks = [self.chunks[i] for i in keep]
        self.vectors = self.vectors[keep] if self.vectors is not None and keep else None
        return removed

    # ---------- query ----------
    def search(self, query, k=None):
        """Return the top-k chunks with cosine similarity scores."""
        k = k or config.TOP_K
        if self.vectors is None or len(self.chunks) == 0:
            return []
        q = embed(query)[0]
        scores = self.vectors @ q
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]

    def get(self, chunk_id):
        for c in self.chunks:
            if c["chunk_id"] == chunk_id:
                return c
        return None

    def documents(self):
        docs = {}
        for c in self.chunks:
            docs[c["doc_id"]] = docs.get(c["doc_id"], 0) + 1
        return docs

    # ---------- persistence ----------
    def save(self, directory=None):
        d = directory or config.INDEX_DIR
        d.mkdir(parents=True, exist_ok=True)
        (d / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False, indent=1), encoding="utf-8")
        if self.vectors is not None:
            np.save(d / "vectors.npy", self.vectors)
        elif (d / "vectors.npy").exists():
            (d / "vectors.npy").unlink()

    def load(self, directory=None):
        d = directory or config.INDEX_DIR
        if (d / "chunks.json").exists():
            self.chunks = json.loads((d / "chunks.json").read_text(encoding="utf-8"))
        if (d / "vectors.npy").exists():
            self.vectors = np.load(d / "vectors.npy")
        return self
