"""BM25-кандидаты top-K для MS MARCO dev / TREC DL и метрики baseline (CPU).

Два режима:
  - локальный: --collection/--candidates/--qrels/--out-dir (файлы на диске);
  - S3 (для DAG): --s3 — качает raw из s3://dvc/msmarco/raw, пишет derived в S3,
    метрики и версии данных логирует в MLflow.

Важно: это наш BM25 (простая токенизация, без стемминга), а не официальный
Anserini-run. Для внутреннего сравнения корректно; для чисел, сравнимых с
литературой, нужен официальный run.

  python -m llmproject.msmarco_bm25 build --part pilot --queries 300 --k 20
  python -m llmproject.msmarco_bm25 build --part holdout --queries 300 --offset 300
  python -m llmproject.msmarco_bm25 build --part dl19 --candidates-name dl19-top1000.tsv.gz \
      --qrels-name dl19-qrels.tsv --queries 200
"""
import argparse
import collections
import gzip
import json
import math
import os
import shutil
import statistics
import tarfile
import tempfile

from llmproject.metrics import ndcg_at_k, ndcg_graded_at_k
from llmproject.prompt_format import build_rerank_prompt

K1, B = 0.82, 0.68
STATS_KEY = "msmarco/derived/bm25-corpus-stats.json"
SOURCE_KEY = "msmarco/raw/collectionandqueries.tar.gz"

PARTS = {
    "pilot": {"offset": 0, "candidates": "top1000.dev.tar.gz", "qrels": "qrels.dev.small.tsv"},
    "holdout": {"offset": 300, "candidates": "top1000.dev.tar.gz", "qrels": "qrels.dev.small.tsv"},
    "dl19": {"offset": 0, "candidates": "dl19-top1000.tsv.gz", "qrels": "dl19-qrels.tsv"},
}


def _open_text(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def tokens(text: str) -> list[str]:
    import re

    return re.findall(r"[a-z0-9]+", text.lower())


def open_candidates(path: str):
    if path.endswith(".tar.gz"):
        tmp = tempfile.mkdtemp(prefix="msmarco-")
        with tarfile.open(path) as t:
            t.extractall(tmp)
        biggest, size = None, -1
        for root, _, files in os.walk(tmp):
            for name in files:
                candidate = os.path.join(root, name)
                if os.path.getsize(candidate) > size:
                    biggest, size = candidate, os.path.getsize(candidate)
        if biggest is None:
            shutil.rmtree(tmp, ignore_errors=True)
            raise SystemExit(f"в {path} нет файлов")
        return biggest, tmp
    return path, None


def scan_queries(path: str) -> dict[str, str]:
    real, tmp = open_candidates(path)
    queries: dict[str, str] = {}
    with _open_text(real) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and parts[0] not in queries:
                queries[parts[0]] = parts[2]
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return queries


def load_candidates(path: str, selected: set[str]) -> dict[str, list[tuple[str, str]]]:
    real, tmp = open_candidates(path)
    by_qid: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    with _open_text(real) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 4 and parts[0] in selected:
                by_qid[parts[0]].append((parts[1], "\t".join(parts[3:])))
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    return by_qid


def load_qrels(path: str) -> dict[str, dict[str, int]]:
    rel: dict[str, dict[str, int]] = collections.defaultdict(dict)
    with _open_text(path) as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 4:
                rel[parts[0]][parts[2]] = int(float(parts[3]))
    return rel


def build(collection: str, candidates: str, qrels_path: str, out_path: str,
          queries_limit: int, offset: int, k: int, corpus_stats: dict | None = None) -> dict:
    print("проход 1: список запросов…", flush=True)
    queries = scan_queries(candidates)
    all_qids = sorted(queries)
    chosen = all_qids[offset : offset + queries_limit]
    print(f"всего запросов {len(all_qids)}, берём {len(chosen)} (offset {offset})", flush=True)

    print("проход 2: кандидаты выбранных запросов…", flush=True)
    by_qid = load_candidates(candidates, set(chosen))
    need = {pid for v in by_qid.values() for pid, _ in v}
    print(f"пар (qid,pid): {sum(len(v) for v in by_qid.values())}, уникальных pid: {len(need)}", flush=True)

    print("считаю статистики коллекции" if corpus_stats is None
          else "использую статистики коллекции из Spark", flush=True)
    df: collections.Counter = collections.Counter()
    kept: dict[str, list[str]] = {}
    if corpus_stats is None:
        n_docs = total_len = 0
        with open(collection, encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                pid, text = parts[0], "\t".join(parts[1:])
                toks = tokens(text)
                n_docs += 1
                total_len += len(toks)
                for term in set(toks):
                    df[term] += 1
                if pid in need:
                    kept[pid] = toks
                if n_docs % 2_000_000 == 0:
                    print(f"  {n_docs} документов, словарь {len(df)}", flush=True)
        avgdl = total_len / max(1, n_docs)
    else:
        n_docs = corpus_stats["n_docs"]
        avgdl = corpus_stats["avgdl"]
        raw_df = corpus_stats["df"]
        if (not isinstance(n_docs, int) or isinstance(n_docs, bool) or n_docs <= 0
                or not isinstance(avgdl, (int, float)) or isinstance(avgdl, bool)
                or not math.isfinite(avgdl) or avgdl <= 0
                or not isinstance(raw_df, dict)
                or any(not isinstance(count, int) or isinstance(count, bool)
                       or count < 0 or count > n_docs for count in raw_df.values())):
            raise ValueError("Некорректные статистики корпуса для BM25")
        required_terms = {term for qid in chosen for term in tokens(queries[qid])}
        missing_terms = required_terms - raw_df.keys()
        if missing_terms:
            raise ValueError(f"В статистиках корпуса отсутствуют {len(missing_terms)} терминов запросов")
        df.update({term: count for term, count in raw_df.items() if count > 0})
        kept = {pid: tokens(text) for pairs in by_qid.values() for pid, text in pairs}
    print(f"документов {n_docs}, avgdl {avgdl:.1f}, терминов {len(df)}, текстов кандидатов {len(kept)}", flush=True)

    idf = {t: math.log(1 + (n_docs - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def bm25(qterms, pid) -> float:
        toks = kept.get(pid)
        if toks is None:
            return -1.0
        dl = len(toks) or 1
        tf = collections.Counter(toks)
        return sum(
            idf.get(t, 0.0) * f * (K1 + 1) / (f + K1 * (1 - B + B * dl / avgdl))
            for t in qterms
            if (f := tf.get(t, 0))
        )

    qrels = load_qrels(qrels_path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    base_ndcg, oracle_ndcg, graded_ndcg, graded_oracle = [], [], [], []
    rel_total = rel_in_top = n_judged = n_with_rel = 0
    n_written = 0

    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for qid in chosen:
            grades = qrels.get(qid, {})
            if not grades:
                continue
            n_judged += 1
            qterms = tokens(queries[qid])
            scored = sorted(((bm25(qterms, pid), pid) for pid, _ in by_qid[qid]), key=lambda x: (-x[0], x[1]))
            scored = [(s, p) for s, p in scored if s >= 0]
            if not scored:
                continue
            ids = [p for _, p in scored]
            rel_ids = {p for p, g in grades.items() if g > 0} & set(ids)
            rel_all = {p for p, g in grades.items() if g > 0}
            if not rel_all:
                continue
            # метрики считаем по ВСЕМ запросам с непустым qrels: если релевантных в пуле нет,
            # запрос входит в среднее с NDCG=0 (иначе знаменатель занижен и число завышено)
            if rel_ids:
                n_with_rel += 1
                rel_total += len(rel_all)
                rel_in_top += sum(1 for p in ids[:k] if p in rel_ids)
                base_ndcg.append(ndcg_at_k(ids, sorted(rel_ids), 10, len(rel_all)))
                inside = [p for p in ids[:k] if p in rel_ids]
                outside = [p for p in ids[:k] if p not in rel_ids]
                oracle_ndcg.append(ndcg_at_k(inside + outside + ids[k:], sorted(rel_ids), 10, len(rel_all)))
                graded_ndcg.append(ndcg_graded_at_k(ids, grades, 10))
                graded_oracle.append(ndcg_graded_at_k(inside + outside + ids[k:], grades, 10))
            else:
                base_ndcg.append(0.0)
                oracle_ndcg.append(0.0)
                graded_ndcg.append(0.0)
                graded_oracle.append(0.0)

            prompt = build_rerank_prompt(
                queries[qid], [(p, " ".join(kept.get(p, []))) for p in ids[:k]]
            )
            out.write(json.dumps({
                "impression_id": qid,
                "user_id": qid,
                "prompt": prompt,
                "shortlist_len": min(k, len(ids)),
                "doc_ids": ids,
                "relevant": [1 if p in rel_ids else 0 for p in ids],
                "rel_grades": [int(grades.get(p, 0)) for p in ids],
                # все оценки qrels по запросу (включая документы вне пула) — нужны для верного IDCG
                "qrels_grades": {str(d): int(g) for d, g in grades.items()},
                "relevant_total": len(rel_all),
            }, ensure_ascii=False) + "\n")
            n_written += 1

    stats = {
        "queries_written": n_written,
        "queries_judged": n_judged,
        "queries_with_relevant_in_pool": n_with_rel,
        "ndcg_at_10": statistics.fmean(base_ndcg) if base_ndcg else 0.0,
        "oracle_topk_ndcg_at_10": statistics.fmean(oracle_ndcg) if oracle_ndcg else 0.0,
        "ndcg_graded_at_10": statistics.fmean(graded_ndcg) if graded_ndcg else 0.0,
        "oracle_graded_at_10": statistics.fmean(graded_oracle) if graded_oracle else 0.0,
        "relevant_in_topk": rel_in_top,
        "relevant_total": rel_total,
        "coverage": rel_in_top / max(1, rel_total),
        "docs_in_collection": n_docs,
        "avgdl": avgdl,
        "scored_terms": len(df),
    }
    print("\nзапросов записано: {queries_written} | с оценками: {queries_judged} | "
          "с релевантным в пуле: {queries_with_relevant_in_pool}".format(**stats))
    print(f"релевантных внутри top-{k}: {rel_in_top}/{rel_total} ({stats['coverage']:.1%})")
    print(f"baseline BM25 NDCG@10 = {stats['ndcg_at_10']:.6f}")
    print(f"oracle top-{k} NDCG@10 = {stats['oracle_topk_ndcg_at_10']:.6f}")
    print(f"graded NDCG@10 = {stats['ndcg_graded_at_10']:.6f} | graded oracle = {stats['oracle_graded_at_10']:.6f}")
    return stats


def _s3():
    """Клиент S3. Ключи — только из окружения (в поде приходят из секрета s3-credentials)."""
    import boto3
    from botocore.config import Config

    access = os.getenv("AWS_ACCESS_KEY_ID")
    secret = os.getenv("AWS_SECRET_ACCESS_KEY")
    missing = [name for name, value in (("AWS_ACCESS_KEY_ID", access), ("AWS_SECRET_ACCESS_KEY", secret)) if not value]
    if missing:
        raise SystemExit(
            "нет учётных данных S3: не заданы " + ", ".join(missing) + ". "
            "Значений по умолчанию нет: локально экспортируйте переменные, в поде — секрет s3-credentials."
        )
    return boto3.client(
        "s3",
        endpoint_url=os.getenv("S3_ENDPOINT", "http://s3.localhost"),
        region_name="us-east-1",
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        config=Config(s3={"addressing_style": "path"}),
    )


def run_s3(args) -> int:
    part = args.part
    spec = PARTS[part]
    tmp = tempfile.mkdtemp(prefix="msmarco-job-")
    s3 = _s3()
    try:
        stats_path = os.path.join(tmp, "corpus-stats.json")
        s3.download_file(args.bucket, STATS_KEY, stats_path)
        with open(stats_path, encoding="utf-8") as file:
            corpus_stats = json.load(file)
        source_etag = s3.head_object(Bucket=args.bucket, Key=SOURCE_KEY)["ETag"]
        if corpus_stats.get("source_etag") != source_etag:
            raise ValueError("Статистики BM25 не соответствуют исходному архиву коллекции")

        raw = {}
        for name in (spec["candidates"], spec["qrels"]):
            dst = os.path.join(tmp, name)
            s3.download_file(args.bucket, f"msmarco/raw/{name}", dst)
            raw[name] = dst
            print(f"скачано msmarco/raw/{name} ({os.path.getsize(dst) / 1e6:.1f} MB)", flush=True)

        out_path = os.path.join(tmp, f"dev-short{args.k}.jsonl")
        stats = build("", raw[spec["candidates"]], raw[spec["qrels"]], out_path,
                      args.queries, spec["offset"], args.k, corpus_stats=corpus_stats)

        key = f"msmarco/derived/{part}-short{args.k}.jsonl"
        s3.upload_file(out_path, args.bucket, key)
        print(f"загружено s3://{args.bucket}/{key} ({os.path.getsize(out_path) / 1e6:.1f} MB)", flush=True)

        _log_mlflow(args, part, key, stats, raw, corpus_stats)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _log_mlflow(args, part: str, key: str, stats: dict, raw: dict,
                corpus_stats: dict | None = None) -> None:
    uri = os.getenv("MLFLOW_TRACKING_URI")
    if not uri:
        print("MLFLOW_TRACKING_URI не задан — метрики не логирую")
        return
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("msmarco-baseline")
    with mlflow.start_run(run_name=f"bm25-{part}-top{args.k}"):
        mlflow.log_params({
            "part": part, "k": args.k, "k1": K1, "b": B,
            "queries": args.queries, "offset": PARTS[part]["offset"],
            "candidates_key": f"msmarco/raw/{PARTS[part]['candidates']}",
            "qrels_key": f"msmarco/raw/{PARTS[part]['qrels']}",
            "raw_sizes_mb": {os.path.basename(p): round(os.path.getsize(p) / 1e6, 1) for p in raw.values()},
            "derived_key": key,
            "corpus_stats_key": STATS_KEY if corpus_stats else "local_scan",
            "corpus_etag": corpus_stats.get("source_etag", "") if corpus_stats else "",
        })
        mlflow.log_metrics({k: float(v) for k, v in stats.items()})
        print(f"MLflow: msmarco-baseline / bm25-{part}-top{args.k} залогировано", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection")
    ap.add_argument("--candidates")
    ap.add_argument("--qrels")
    ap.add_argument("--out-dir")
    ap.add_argument("--queries", type=int, default=300)
    ap.add_argument("--qid-offset", type=int, default=0)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--part", choices=sorted(PARTS), help="набор: pilot | holdout | dl19 (режим S3)")
    ap.add_argument("--s3", action="store_true", help="качать raw из S3 и писать derived в S3 + MLflow")
    ap.add_argument("--bucket", default="dvc")
    args = ap.parse_args(argv)

    if args.s3 or args.part and not args.collection:
        if not args.part:
            ap.error("--s3 требует --part")
        return run_s3(args)

    if not (args.collection and args.candidates and args.qrels and args.out_dir):
        ap.error("локальный режим требует --collection --candidates --qrels --out-dir")
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"dev-short{args.k}.jsonl")
    stats = build(args.collection, args.candidates, args.qrels, out_path,
                  args.queries, args.qid_offset, args.k)
    print(f"файл: {out_path}")
    if os.getenv("MLFLOW_TRACKING_URI"):
        _log_mlflow(args, args.part or "local", out_path, stats, {})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
