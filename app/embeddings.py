"""Stage 2: turn text into vectors.

Default: sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0, 384 dims, runs on CPU).
Vectors are L2-normalised, so cosine similarity == dot product.

The "hash" backend is a tiny bag-of-words hashing embedder with no download. It is only
used for offline unit tests (EMBED_BACKEND=hash); it is NOT a good semantic model.
"""
import re
import zlib

import numpy as np

from app import config

_model = None
HASH_DIM = 512


def _hash_embed(texts):
    vecs = np.zeros((len(texts), HASH_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for tok in re.findall(r"[a-z0-9]+", t.lower()):
            vecs[i, zlib.crc32(tok.encode()) % HASH_DIM] += 1.0
    return vecs


def _st_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(config.EMBED_MODEL, device="cpu")
    return _model


def embed(texts):
    """Return a (n, dim) float32 array of unit-length vectors."""
    if isinstance(texts, str):
        texts = [texts]
    if not texts:
        return np.zeros((0, dim()), dtype=np.float32)
    if config.EMBED_BACKEND == "hash":
        vecs = _hash_embed(texts)
    else:
        vecs = _st_model().encode(texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True)
        vecs = vecs.astype(np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vecs / norms


def dim():
    if config.EMBED_BACKEND == "hash":
        return HASH_DIM
    return _st_model().get_sentence_embedding_dimension()
