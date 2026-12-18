"""Evaluate the three retrieval strategies (vector / graph / hybrid) on the same question set.

    python -m eval.run_eval                       # all modes, all questions
    python -m eval.run_eval --modes vector hybrid --sleep 2

Metrics (all reported per mode and per question type):
  doc_recall      fraction of the expected source documents that appear in the retrieved context
                  (for multi-hop questions this needs BOTH documents)
  answer_correct  status is "answered" AND every keyword group appears in the answer
  status_correct  the system chose the right status: answered / not_found / ambiguous
  citation_prec   fraction of cited sources that come from an expected document
  latency_s       end-to-end time per question

Outputs: eval/results/<timestamp>_per_question.csv  and  <timestamp>_summary.md
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

from app.knowledge_base import KnowledgeBase
from app.qa import answer

HERE = Path(__file__).parent


def keyword_match(text, groups):
    t = (text or "").lower()
    return all(any(alt.lower() in t for alt in group) for group in groups)


def score(q, res):
    retrieved_docs = {c["doc_id"] for c in res["retrieved_chunks"]} | {f["chunk_id"].split("::")[0] for f in res["graph_facts"]}
    exp = set(q["expected_docs"])
    row = {
        "id": q["id"], "type": q["type"], "mode": res["mode"], "question": q["question"],
        "status": res["status"], "expected_status": q["expected_status"],
        "status_correct": int(res["status"] == q["expected_status"]),
        "doc_recall": round(len(exp & retrieved_docs) / len(exp), 3) if exp else "",
        "answer_correct": "", "citation_prec": "",
        "latency_s": round(res["timings"].get("total_ms", 0) / 1000, 2),
        "n_chunks": len(res["retrieved_chunks"]), "n_facts": len(res["graph_facts"]),
        "linked_entities": "; ".join(res["linked_entities"]),
        "answer": res["answer"].replace("\n", " "),
    }
    if q["expected_status"] == "answered":
        row["answer_correct"] = int(res["status"] == "answered" and keyword_match(res["answer"], q["keywords"]))
        if res["sources"]:
            row["citation_prec"] = round(sum(s["doc_id"] in exp for s in res["sources"]) / len(res["sources"]), 3)
    return row


def mean(vals):
    vals = [v for v in vals if v != ""]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarise(rows, modes):
    lines = ["# Evaluation summary", ""]
    lines.append("## Overall (by mode)\n")
    lines.append("| Mode | Answer accuracy (answerable) | Status accuracy (all) | Doc recall | Citation precision | Avg latency (s) |")
    lines.append("|---|---|---|---|---|---|")
    for m in modes:
        r = [x for x in rows if x["mode"] == m]
        lines.append(f"| {m} | {mean([x['answer_correct'] for x in r])} | {mean([x['status_correct'] for x in r])} | "
                     f"{mean([x['doc_recall'] for x in r])} | {mean([x['citation_prec'] for x in r])} | {mean([x['latency_s'] for x in r])} |")
    lines.append("\n## By question type\n")
    lines.append("| Type | Mode | n | Answer acc. | Status acc. | Doc recall |")
    lines.append("|---|---|---|---|---|---|")
    by = defaultdict(list)
    for x in rows:
        by[(x["type"], x["mode"])].append(x)
    for t in ("single_hop", "multi_hop", "absent", "ambiguous"):
        for m in modes:
            r = by.get((t, m), [])
            if r:
                lines.append(f"| {t} | {m} | {len(r)} | {mean([x['answer_correct'] for x in r]) if t in ('single_hop','multi_hop') else '-'} | "
                             f"{mean([x['status_correct'] for x in r])} | {mean([x['doc_recall'] for x in r]) if t != 'absent' else '-'} |")
    lines.append("\n## Failures (for error analysis)\n")
    for x in rows:
        if x["status_correct"] == 0 or x["answer_correct"] == 0:
            lines.append(f"- **{x['id']} / {x['mode']}** ({x['type']}): got `{x['status']}` (expected `{x['expected_status']}`), "
                         f"entities linked: {x['linked_entities'] or 'none'}. Answer: {x['answer'][:200]}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", default=["vector", "graph", "hybrid"])
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--sleep", type=float, default=0.0, help="pause between questions (API rate limits)")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    questions = json.loads(Path(args.questions).read_text())
    if args.limit:
        questions = questions[: args.limit]
    kb = KnowledgeBase().load()
    if not kb.vectors.chunks:
        raise SystemExit("Knowledge base is empty - run: python -m scripts.build_index")

    rows = []
    for m in args.modes:
        for i, q in enumerate(questions, 1):
            try:
                res = answer(kb, q["question"], mode=m)
                row = score(q, res)
            except Exception as e:
                row = {"id": q["id"], "type": q["type"], "mode": m, "question": q["question"], "status": "error",
                       "expected_status": q["expected_status"], "status_correct": 0, "doc_recall": 0,
                       "answer_correct": 0 if q["expected_status"] == "answered" else "", "citation_prec": "",
                       "latency_s": 0, "n_chunks": 0, "n_facts": 0, "linked_entities": "", "answer": f"ERROR {e}"}
            rows.append(row)
            print(f"[{m:6}] {i:2}/{len(questions)} {q['id']:4} status={row['status']:9} "
                  f"correct={row['answer_correct']!s:2} recall={row['doc_recall']}", flush=True)
            if args.sleep:
                time.sleep(args.sleep)

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    with open(out / f"{stamp}_per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarise(rows, args.modes)
    (out / f"{stamp}_summary.md").write_text(summary, encoding="utf-8")
    print("\n" + summary.split("## Failures")[0])
    print(f"Saved to {out}/{stamp}_*")


if __name__ == "__main__":
    main()
