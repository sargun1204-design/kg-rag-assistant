"""Measure knowledge-graph extraction quality by manual checking (human evaluation).

Step 1 - export a random sample of extracted triples with their source text:
    python -m eval.triple_quality sample --n 50
    -> eval/results/triples_to_label.csv

Step 2 - open the CSV, read each source sentence, and put 1 (correct) or 0 (wrong) in the
"correct" column. Save it.

Step 3 - compute precision:
    python -m eval.triple_quality score eval/results/triples_to_label.csv
"""
import argparse
import csv
import random
from pathlib import Path

from app.knowledge_base import KnowledgeBase

OUT = Path(__file__).parent / "results"


def sample(n, seed):
    kb = KnowledgeBase().load()
    edges = list(kb.graph.g.edges(data=True))
    random.Random(seed).shuffle(edges)
    OUT.mkdir(exist_ok=True)
    path = OUT / "triples_to_label.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["head", "relation", "tail", "chunk_id", "source_text", "correct"])
        for u, v, d in edges[:n]:
            ch = kb.vectors.get(d["chunk_id"]) or {}
            w.writerow([kb.graph.g.nodes[u]["name"], d["relation"], kb.graph.g.nodes[v]["name"], d["chunk_id"], ch.get("text", ""), ""])
    print(f"Wrote {min(n, len(edges))} triples to {path}. Fill the 'correct' column with 1/0, then run 'score'.")


def score(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    labelled = [r for r in rows if r["correct"].strip() in ("0", "1")]
    if not labelled:
        raise SystemExit("No rows labelled yet.")
    good = sum(r["correct"].strip() == "1" for r in labelled)
    print(f"Triple precision: {good}/{len(labelled)} = {good / len(labelled):.1%}")
    by_rel = {}
    for r in labelled:
        by_rel.setdefault(r["relation"], []).append(r["correct"].strip() == "1")
    print("Errors by relation:", {k: f"{sum(v)}/{len(v)}" for k, v in by_rel.items() if not all(v)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=50)
    s.add_argument("--seed", type=int, default=42)
    c = sub.add_parser("score")
    c.add_argument("path")
    a = ap.parse_args()
    sample(a.n, a.seed) if a.cmd == "sample" else score(a.path)
