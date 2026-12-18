r"""The KnowledgeBase ties the stores together and runs the full ingestion pipeline:

    file -> load pages -> clean -> chunk -> embed -> vector index
                                        \-> LLM triple extraction -> entity resolution -> graph

Re-ingesting a file with the same name REPLACES the old version (document-update behaviour).
"""
import threading
import time
from pathlib import Path

from app import config
from app.graph_store import GraphStore
from app.ingest import SUPPORTED, chunk_document
from app.kg_extract import extract_from_chunk
from app.vector_store import VectorStore


class KnowledgeBase:
    def __init__(self, index_dir=None):
        self.index_dir = Path(index_dir or config.INDEX_DIR)
        self.vectors = VectorStore()
        self.graph = GraphStore()
        self.lock = threading.RLock()

    def load(self):
        with self.lock:
            self.vectors.load(self.index_dir)
            self.graph.load(self.index_dir)
        return self

    def save(self):
        with self.lock:
            self.vectors.save(self.index_dir)
            self.graph.save(self.index_dir)

    def ingest_file(self, path: Path, doc_id=None, progress=None, save=True):
        """Process one document. The slow part (LLM extraction) runs outside the lock,
        so the app keeps answering questions while a document is being ingested."""
        path = Path(path)
        doc_id = doc_id or path.name
        t0 = time.time()
        chunks = chunk_document(path, doc_id)
        extractions = []
        for i, ch in enumerate(chunks):
            extractions.append(extract_from_chunk(ch.text))
            if progress:
                progress(i + 1, len(chunks))
        with self.lock:
            replaced = doc_id in self.vectors.documents()
            if replaced:
                self.remove_document(doc_id, save=False)
            self.vectors.add([c.to_dict() for c in chunks])
            n_edges = sum(self.graph.add_extraction(ex, ch.chunk_id) for ch, ex in zip(chunks, extractions))
            if save:
                self.save()
        return {
            "doc_id": doc_id, "chunks": len(chunks), "edges_added": n_edges,
            "entities_extracted": sum(len(e["entities"]) for e in extractions),
            "replaced_existing": replaced, "seconds": round(time.time() - t0, 1),
        }

    def ingest_folder(self, folder: Path, verbose=True):
        results = []
        files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in SUPPORTED)
        for f in files:
            if verbose:
                print(f"Ingesting {f.name} ...", flush=True)
            r = self.ingest_file(f, save=False)
            if verbose:
                print(f"   {r}", flush=True)
            results.append(r)
        self.save()
        return results

    def remove_document(self, doc_id, save=True):
        with self.lock:
            n_chunks = self.vectors.remove_document(doc_id)
            n_edges = self.graph.remove_document(doc_id)
            if save:
                self.save()
        return {"doc_id": doc_id, "chunks_removed": n_chunks, "edges_removed": n_edges}

    def stats(self):
        with self.lock:
            return {"documents": self.vectors.documents(), "chunks": len(self.vectors.chunks), "graph": self.graph.stats()}
