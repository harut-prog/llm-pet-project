"""Парное сравнение LLM-прогона с baseline по одному протоколу (CPU).

Считает три варианта одной метрики на одних и тех же запросах:
  - valid:   только корректные ответы (status ok/repaired);
  - строгий: невалидные/таймауты = 0;
  - полный путь: невалидные/таймауты заменяются baseline (как в проде).
Плюс boostrap-CI парной разницы «полный путь vs baseline» и разбивка статусов.

  python scripts/msmarco_paired_eval.py preds-llm.jsonl preds-baseline.jsonl --timeout-s 8
"""
import argparse
import json
import statistics

from llmproject.bootstrap import bootstrap_paired_diff


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                idx = line.find('{"impression_id"', 1)
                if idx < 0:
                    continue
                r = json.loads(line[idx:])
            out.setdefault(r["impression_id"], r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("llm_dump")
    ap.add_argument("baseline_dump")
    ap.add_argument("--timeout-s", type=float, default=8.0)
    ap.add_argument("--metric", choices=("binary", "graded"), default="binary",
                    help="graded нужен для DL19: оценки 0..3, IDCG по всему qrels")
    ap.add_argument("--n-iter", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    llm, base = load(args.llm_dump), load(args.baseline_dump)
    ids = sorted(set(llm) & set(base))
    if not ids:
        raise SystemExit("нет общих impression_id")

    key = "ndcg10_graded" if args.metric == "graded" else "ndcg10"
    limit_ms = args.timeout_s * 1000
    usable = {"ok", "repaired"}

    def llm_value(r):
        ok = r["status"] in usable and r["latency_ms"] <= limit_ms
        return r.get(key, 0.0) if ok else base[r["impression_id"]].get(key, 0.0), ok

    full_pairs, strict_pairs = [], []
    vl, strict, lat = [], [], []
    for i in ids:
        fb = base[i].get(key, 0.0)
        value, ok = llm_value(llm[i])
        full_pairs.append((llm[i]["user_id"] or i, value, fb))
        strict_pairs.append((llm[i]["user_id"] or i, llm[i].get(key, 0.0) if ok else 0.0, fb))
        if ok:
            vl.append(llm[i].get(key, 0.0))
        strict.append(llm[i].get(key, 0.0) if ok else 0.0)
        lat.append(llm[i]["latency_ms"])

    statuses = {}
    for i in ids:
        statuses[llm[i]["status"]] = statuses.get(llm[i]["status"], 0) + 1
    base_mean = statistics.fmean(base[i].get(key, 0.0) for i in ids)

    print(f"общих запросов: {len(ids)} | статусы: {statuses}")
    print(f"baseline: NDCG@10 = {base_mean:.6f}")
    print(f"LLM, только пригодные ответы ({len(vl)}): {statistics.fmean(vl):.6f}" if vl else "нет пригодных")
    print(f"LLM, строгий (невалидный=0): {statistics.fmean(strict):.6f}")
    print(f"LLM, полный путь (fallback={base_mean:.4f}): {statistics.fmean(p[1] for p in full_pairs):.6f}")

    for name, pairs in (("полный путь", full_pairs), ("строгий", strict_pairs)):
        res = bootstrap_paired_diff(pairs, n_iter=args.n_iter, seed=args.seed)
        wins = sum(1 for p in pairs if p[1] > p[2]) / len(pairs)
        losses = sum(1 for p in pairs if p[1] < p[2]) / len(pairs)
        print(f"{name}: разница {res['point_diff']:+.6f} "
              f"CI [{res['ci_low']:+.6f}, {res['ci_high']:+.6f}] "
              f"(лучше {wins:.1%}, хуже {losses:.1%}, одинаково {1 - wins - losses:.1%})")

    ordered = sorted(lat)
    p50 = ordered[len(ordered) // 2]
    p95 = ordered[min(int(len(ordered) * 0.95), len(ordered) - 1)]
    over = sum(1 for x in lat if x > limit_ms)
    print(f"задержка p50/p95 = {p50:.0f} / {p95:.0f} мс | дольше {args.timeout_s:g} с: {over}")


if __name__ == "__main__":
    main()
