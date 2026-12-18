"""Build (or rebuild) the knowledge base from a folder of documents.

    python -m scripts.build_index                 # uses data/sample_docs
    python -m scripts.build_index --docs my_docs  # your own folder
    python -m scripts.build_index --fresh         # delete the old index first

LLM extraction results are cached in data/cache, so a rebuild is cheap.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from app import config
from app.knowledge_base import KnowledgeBase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", default=str(config.DOCS_DIR))
    ap.add_argument("--fresh", action="store_true", help="delete the existing index first")
    args = ap.parse_args()

    if args.fresh and config.INDEX_DIR.exists():
        shutil.rmtree(config.INDEX_DIR)
        config.INDEX_DIR.mkdir(parents=True)

    t = time.time()
    kb = KnowledgeBase().load()
    kb.ingest_folder(Path(args.docs))
    s = kb.stats()
    print("\n=== Knowledge base built in %.1fs ===" % (time.time() - t))
    print(f"Documents: {len(s['documents'])}   Chunks: {s['chunks']}")
    print(f"Entities: {s['graph']['nodes']}   Relations: {s['graph']['edges']}")
    print("Entity types:", json.dumps(s["graph"]["entity_types"]))
    print("Top relations:", json.dumps(s["graph"]["top_relations"]))
    print("Most connected:", ", ".join(f"{h['entity']} ({h['degree']})" for h in s["graph"]["hubs"]))


if __name__ == "__main__":
    main()
