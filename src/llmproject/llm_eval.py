"""Оценка LLM-ранжировщика на фиксированной подвыборке validation + парное сравнение.

Что важно (и чего не хватало раньше):
- подвыборка детерминированная (`--sample N --seed 42`), одинаковая для всех моделей;
- параллельные запросы (`--workers`), иначе 30k impression'ов считаются часами;
- считаются не только NDCG/MRR, но и **доля валидных перестановок** — если модель
  выдаёт мусор, метрика «на валидных» завышена, поэтому печатается и строгий вариант
  (невалидный ответ = 0);
- результаты по impression'ам сохраняются в JSONL, чтобы потом сравнить две модели
  парно (`--compare a.jsonl b.jsonl`) с bootstrap-CI по пользователям.

Примеры:
  python -m llmproject.llm_eval eval.jsonl --model base --sample 300 --workers 6
  python -m llmproject.llm_eval --compare preds-zeroshot.jsonl preds-identity.jsonl
"""
import argparse
import json
import os
import random
import statistics
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from llmproject.bootstrap import bootstrap_paired_diff
from llmproject.metrics import mrr, ndcg_at_k, ndcg_graded_at_k
from llmproject.prompt_format import parse_partial, parse_permutation

BASELINE_NDCG10 = 0.346


SAFETY_TIMEOUT_S = 300


def call_vllm(prompt, base_url, model, max_tokens=2048, timeout_s=0):
    """Запрос к vLLM.

    timeout_s > 0 — предел ожидания ответа (requests timeout: сетевой, не общий дедлайн запроса);
    timeout_s = 0 — без ограничения для замера латентности, с защитным пределом SAFETY_TIMEOUT_S.
    """
    resp = requests.post(
        f"{base_url}/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout_s if timeout_s and timeout_s > 0 else SAFETY_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def parse_indices(out, k):
    """Оставлено для совместимости: то же, что `prompt_format.parse_permutation`."""
    return parse_permutation(out, k)


def _eligible_rows(path: str) -> list[tuple[int, str, str]]:
    """Смещения строк, пригодных для оценки (>=2 кандидатов и есть клики)."""
    rows = []
    with open(path, "rb") as f:
        offset = 0
        for raw in f:
            start = offset
            offset += len(raw)
            if not raw.strip():
                continue
            row = json.loads(raw)
            doc_ids, rel = row["doc_ids"], row["relevant"]
            if len(doc_ids) < 2 or (row.get("relevant_total", sum(rel)) == 0):
                continue
            rows.append((start, str(row["impression_id"]), str(row.get("user_id", ""))))
    return rows


def _read_at(f, offset: int):
    f.seek(offset)
    return json.loads(f.readline())


def _pct(values, q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(int(len(ordered) * q), len(ordered) - 1)]


def _valid_prefix(out: str, k: int) -> int:
    """Сколько первых номеров подряд корректны (различны и в диапазоне 1..k).

    Диагностика: '0 валидных перестановок' может означать и полный мусор, и
    ответ, которому не хватило одного номера в конце.
    """
    seen = set()
    count = 0
    for token in out.replace("\n", ",").replace(";", ",").split(","):
        token = token.strip().strip(".")
        if not token:
            continue
        try:
            value = int(token)
        except ValueError:
            break
        if value < 1 or value > k or value in seen:
            break
        seen.add(value)
        count += 1
    return count


def evaluate(args) -> int:
    rows = _eligible_rows(args.eval_file)
    if not rows:
        print("нет пригодных impression'ов", flush=True)
        return 1
    n_eligible = len(rows)
    if args.sample and args.sample < n_eligible:
        picked = sorted(random.Random(args.seed).sample(range(n_eligible), args.sample))
        rows = [rows[i] for i in picked]
    print(f"к оценке: {len(rows)} impression'ов (пригодных всего {n_eligible})", flush=True)

    with open(args.eval_file, "rb") as f:
        payloads = [_read_at(f, off) for off, _, _ in rows]

    if args.extract_only:
        out_path = args.subset_out or os.path.join(tempfile.gettempdir(), "llmops-eval", f"subset-{args.sample}-{args.seed}.jsonl")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in payloads:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"подвыборка {len(payloads)} impression'ов -> {out_path}")
        return 0

    def work(item):
        (_, impression_id, user_id), row = item
        # модель возвращает перестановку топ-K (shortlist_len), doc_ids содержит весь
        # список: индексы 1..K указывают на первые K документов
        ids_key, rel_key = "doc_ids", "relevant"
        k = int(row.get("shortlist_len") or len(row[ids_key]))
        t0 = time.perf_counter()
        try:
            out = call_vllm(row["prompt"], args.base_url, args.model, args.max_tokens, args.timeout_s)
            idxs = parse_permutation(out, k)
        except requests.exceptions.Timeout:
            # жёсткий обрыв по таймауту: в проде это fallback, и латентность здесь измерена
            return {"impression_id": impression_id, "user_id": user_id, "n_candidates": k,
                    "status": "timeout", "latency_ms": (time.perf_counter() - t0) * 1000}
        except Exception as e:  # noqa: BLE001
            return {"impression_id": impression_id, "user_id": user_id, "n_candidates": k,
                    "status": "error", "error": str(e)[:200], "latency_ms": (time.perf_counter() - t0) * 1000}
        latency = (time.perf_counter() - t0) * 1000
        repaired = False
        kept = k
        if idxs is None and args.repair_partial:
            order, kept = parse_partial(out, k)
            if order:
                idxs = order
                repaired = True
        if idxs is None:
            return {"impression_id": impression_id, "user_id": user_id, "n_candidates": k,
                    "status": "invalid", "raw": out[:200], "prefix_valid": _valid_prefix(out, k),
                    "latency_ms": latency}
        ranked = [row[ids_key][j - 1] for j in idxs]
        full_ranking = ranked + row[ids_key][k:]
        clicked_ids = [nid for nid, c in zip(row[ids_key], row[rel_key], strict=True) if c == 1]
        row_out = {
            "impression_id": impression_id,
            "user_id": user_id,
            "n_candidates": k,
            "status": "repaired" if repaired else "ok",
            "kept": kept,
            "ndcg5": ndcg_at_k(full_ranking, clicked_ids, 5, row.get("relevant_total")),
            "ndcg10": ndcg_at_k(full_ranking, clicked_ids, 10, row.get("relevant_total")),
            "mrr": mrr(full_ranking, clicked_ids),
            "latency_ms": latency,
        }
        qrels_grades = row.get("qrels_grades")
        if qrels_grades:
            # graded NDCG: IDCG по всем оценкам qrels, включая документы вне пула
            row_out["ndcg10_graded"] = ndcg_graded_at_k(
                full_ranking, {d: int(g) for d, g in qrels_grades.items()}, 10
            )
        if args.dump_ranks:
            # порядок, который выдала модель (первые k позиций = перестановка shortlist)
            row_out["ranked"] = ranked
        return row_out

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(work, zip(rows, payloads, strict=False)), start=1):
            results.append(res)
            if i % 50 == 0:
                ok = [r for r in results if r["status"] == "ok"]
                mean10 = statistics.fmean(r["ndcg10"] for r in ok) if ok else 0.0
                print(f"... {i}/{len(rows)} valid={len(ok) / i:.3f} NDCG@10(valid)={mean10:.4f}", flush=True)

    out_path = args.out or os.path.join(
        tempfile.gettempdir(), "llmops-eval", f"preds-{args.model.replace('/', '_')}-{int(time.time())}.jsonl"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    n = len(results)
    ok = [r for r in results if r["status"] in ("ok", "repaired")]
    repaired_n = sum(1 for r in results if r["status"] == "repaired")
    invalid = sum(1 for r in results if r["status"] == "invalid")
    timeouts = sum(1 for r in results if r["status"] == "timeout")
    errors = sum(1 for r in results if r["status"] == "error")
    lat = [r["latency_ms"] for r in results]
    limit_ms = args.timeout_s * 1000 if args.timeout_s else 8000
    over_api = sum(1 for x in lat if x > 8000)

    def usable(r):
        return r["status"] in ("ok", "repaired") and r["latency_ms"] <= limit_ms

    print("\n=== Итог ===")
    print(f"impression'ов      : {n}")
    print(f"пригодных ответов  : {len(ok)} ({len(ok) / n:.3f}), из них починено: {repaired_n} | "
          f"invalid {invalid} | timeout {timeouts} | error {errors}")
    if args.timeout_s:
        print(f"режим              : предел ожидания ответа {args.timeout_s:g} с "
              f"(requests timeout; сетевой, не общий дедлайн)")
    else:
        print(f"режим              : без ограничения, защитный предел {SAFETY_TIMEOUT_S} с "
              f"(замер реальной латентности)")
    if ok:
        m5 = statistics.fmean(r["ndcg5"] for r in ok)
        m10 = statistics.fmean(r["ndcg10"] for r in ok)
        mr = statistics.fmean(r["mrr"] for r in ok)
        strict10 = statistics.fmean(r["ndcg10"] if r["status"] in ("ok", "repaired") else 0.0 for r in results)
        strict_mrr = statistics.fmean(r["mrr"] if r["status"] in ("ok", "repaired") else 0.0 for r in results)
        print(f"NDCG@5 (valid)     : {m5:.4f}")
        print(f"NDCG@10 (valid)    : {m10:.4f}")
        print(f"MRR    (valid)     : {mr:.4f}")
        print(f"NDCG@10 (строгий: невалидные/ошибки = 0)         : {strict10:.4f}")
        print(f"MRR     (строгий)                                : {strict_mrr:.4f}")
        graded = [r["ndcg10_graded"] for r in ok if "ndcg10_graded" in r]
        if graded:
            strict_graded = statistics.fmean(
                r.get("ndcg10_graded", 0.0) if r["status"] in ("ok", "repaired") else 0.0 for r in results
            )
            print(f"NDCG@10 graded (valid)                           : {statistics.fmean(graded):.4f}")
            print(f"NDCG@10 graded (строгий)                         : {strict_graded:.4f}")
        if args.fallback_dump:
            fb = _load_dump(args.fallback_dump)
            missing = [r["impression_id"] for r in results if r["impression_id"] not in fb]
            if missing:
                msg = (f"в fallback-дампе нет {len(missing)} из {n} impression_id "
                       f"(например {missing[:5]}); метрика полного пути была бы смещена")
                if not args.allow_missing_fallback:
                    raise SystemExit(f"ОШИБКА: {msg}. Прогони baseline на тех же id или передай "
                                     f"--allow-missing-fallback, чтобы посчитать с нулями.")
                print(f"ВНИМАНИЕ: {msg}; считаю отсутствующие как 0")

            def fallback10(r):
                return float(fb.get(r["impression_id"], {}).get("ndcg10", 0.0))

            system10 = statistics.fmean(
                r["ndcg10"] if usable(r) else fallback10(r)
                for r in results
            )
            fb_only = statistics.fmean(fallback10(r) for r in results)
            replaced = sum(1 for r in results if not usable(r))
            print(f"NDCG@10 (полный путь: невалидный ответ ИЛИ таймаут -> TF-IDF): {system10:.4f}")
            print(f"  заменено на TF-IDF: {replaced}/{n} ({replaced / n:.3f}), из них по таймауту: {timeouts}")

            def fallback_graded(r):
                return fb.get(r["impression_id"], {}).get("ndcg10_graded")

            if fb and all(fallback_graded(r) is not None for r in results) and graded:
                system_graded = statistics.fmean(
                    r.get("ndcg10_graded", 0.0) if usable(r) else float(fallback_graded(r))
                    for r in results
                )
                print(f"NDCG@10 graded (полный путь)                                : {system_graded:.4f}")
            print(f"NDCG@10 (только TF-IDF на этих impression'ах)               : {fb_only:.4f}")
    print(f"latency ms p50/p95 : {_pct(lat, 0.5):.0f} / {_pct(lat, 0.95):.0f}")
    if not args.timeout_s:
        print(f"дольше прод-таймаута 8 с: {over_api} ({over_api / n:.3f}) — столько уйдёт в fallback на реальном сервисе")
    bad = [r for r in results if r["status"] == "invalid"]
    if bad:
        proper = [r for r in bad if r.get("prefix_valid", 0) == r["n_candidates"]]
        avg_prefix = statistics.fmean(r.get("prefix_valid", 0) / max(1, r["n_candidates"]) for r in bad)
        print(f"невалидные: {len(bad)}, из них с полным набором номеров в неверном формате: {len(proper)}, "
              f"средняя доля корректного префикса: {avg_prefix:.2f}")
    print(f"результаты         : {out_path}")
    return 0


def _load_dump(path: str) -> dict:
    """Читает per-impression дамп; терпит склеенные строки (бывает при обрыве записи)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                rows = [json.loads(line)]
            except json.JSONDecodeError:
                rows = []
                idx = line.find('{"impression_id"', 1)
                if idx > 0:
                    try:
                        rows = [json.loads(line[idx:])]
                    except json.JSONDecodeError:
                        rows = []
            for r in rows:
                out.setdefault(r["impression_id"], r)
    return out


def compare(a_path: str, b_path: str, fallback_path: str = "") -> int:
    a, b = _load_dump(a_path), _load_dump(b_path)
    shared = sorted(set(a) & set(b))
    if not shared:
        print("нет общих impression'ов")
        return 1

    def value(r, key):
        return float(r.get(key, 0.0)) if r["status"] == "ok" else 0.0

    pairs = [(a[i]["user_id"] or a[i]["impression_id"], value(a[i], "ndcg10"), value(b[i], "ndcg10")) for i in shared]
    res = bootstrap_paired_diff(pairs)
    mean_a = statistics.fmean(p[1] for p in pairs)
    mean_b = statistics.fmean(p[2] for p in pairs)
    wins = sum(1 for p in pairs if p[1] > p[2])
    valid_a = sum(1 for i in shared if a[i]["status"] == "ok") / len(shared)
    valid_b = sum(1 for i in shared if b[i]["status"] == "ok") / len(shared)

    print(f"общих impression'ов: {len(shared)}")
    print(f"A ({a_path}): NDCG@10 строгий = {mean_a:.4f}, valid = {valid_a:.3f}")
    print(f"B ({b_path}): NDCG@10 строгий = {mean_b:.4f}, valid = {valid_b:.3f}")
    print(f"разница A-B = {mean_a - mean_b:+.4f}  bootstrap95% [{res['ci_low']:+.4f}, {res['ci_high']:+.4f}]"
          f"  (кластеров: {res['n_users']})")
    print(f"A лучше B в {wins}/{len(shared)} impression'ов ({wins / len(shared):.3f})")

    if fallback_path:
        fb = _load_dump(fallback_path)
        sys_a = statistics.fmean(
            a[i]["ndcg10"] if a[i]["status"] == "ok" else float(fb.get(i, {}).get("ndcg10", 0.0)) for i in shared
        )
        sys_b = statistics.fmean(
            b[i]["ndcg10"] if b[i]["status"] == "ok" else float(fb.get(i, {}).get("ndcg10", 0.0)) for i in shared
        )
        sys_fb = statistics.fmean(float(fb.get(i, {}).get("ndcg10", 0.0)) for i in shared)
        print(f"\nсистемно (невалидные/ошибки -> fallback из {fallback_path}):")
        print(f"  A = {sys_a:.4f} | B = {sys_b:.4f} | только fallback = {sys_fb:.4f}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval_file", nargs="?")
    ap.add_argument("--base-url", default="http://127.0.0.1:18000/v1")
    ap.add_argument("--model", default="base")
    ap.add_argument("--sample", type=int, default=0, help="0 — все impression'ы")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=6, help="параллельные запросы; на 3090 безопасно 4-8")
    ap.add_argument("--timeout-s", type=float, default=8.0, help="порог API: дольше -> fallback на TF-IDF")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default="")
    ap.add_argument("--subset-out", default="", help="куда сохранить выбранную подвыборку (для baseline/других моделей)")
    ap.add_argument("--extract-only", action="store_true", help="только сохранить подвыборку, без генерации")
    ap.add_argument("--fallback-dump", default="", help="per-impression дамп fallback: невалидные ответы считаются как fallback")
    ap.add_argument("--repair-partial", action="store_true",
                    help="достраивать неполный ответ до перестановки (правило: префикс из ответа + хвост в порядке ретривера)")
    ap.add_argument("--dump-ranks", action="store_true", help="писать в дамп порядок ID от модели (для смешивания рангов)")
    ap.add_argument("--allow-missing-fallback", action="store_true",
                    help="не падать, если в fallback-дампе нет части impression_id (считать их нулём)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()

    if args.compare:
        return compare(*args.compare, fallback_path=args.fallback_dump)
    if not args.eval_file:
        ap.error("нужен eval_file (или --compare A B)")
    return evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
