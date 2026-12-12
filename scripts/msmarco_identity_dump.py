#!/usr/bin/env python
"""Готовит identity-дамп BM25 для holdout (fallback-база для парного сравнения).

NDCG@10 считается по всему qrels (relevant_total), запросы без релевантных в пуле
входят нулём — тот же протокол, что в DAG и в llm_eval.
"""
import argparse
import json

from llmproject.metrics import ndcg_at_k, ndcg_graded_at_k

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
args = ap.parse_args()
src, dst = args.src, args.dst

n = 0
with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8", newline="\n") as g:
    for line in f:
        r = json.loads(line)
        rel = [d for d, c in zip(r["doc_ids"], r["relevant"], strict=True) if c == 1]
        value = ndcg_at_k(r["doc_ids"], rel, 10, r["relevant_total"])
        row = {
            "impression_id": r["impression_id"],
            "user_id": r["user_id"],
            "n_candidates": r["shortlist_len"],
            "status": "ok",
            "ndcg5": 0.0,
            "ndcg10": value,
            "mrr": 0.0,
            "latency_ms": 0.0,
        }
        qrels_grades = r.get("qrels_grades")
        if qrels_grades:
            row["ndcg10_graded"] = ndcg_graded_at_k(
                r["doc_ids"], {d: int(v) for d, v in qrels_grades.items()}, 10
            )
        g.write(json.dumps(row, ensure_ascii=False) + "\n")
        n += 1

print(f"{n} строк -> {dst}")
