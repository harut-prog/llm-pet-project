"""Один раз вычисляет корпусные статистики BM25 для всех частей MS MARCO через Spark."""

import argparse
import collections
import json
import os
import shutil
import tarfile
import tempfile

from pyspark.sql import SparkSession

from llmproject.msmarco_bm25 import SOURCE_KEY, STATS_KEY, _s3, scan_queries, tokens


def query_terms(dev_queries: str, dl19_candidates: str) -> set[str]:
    """Собирает термины запросов тех же срезов, которые обрабатывают CPU-задачи."""
    dev = {}
    with open(dev_queries, encoding="utf-8", errors="replace") as file:
        for line in file:
            qid, query = line.rstrip("\n").split("\t", 1)
            dev[qid] = query
    dl19 = scan_queries(dl19_candidates)
    chosen = [dev[qid] for qid in sorted(dev)[:600]]
    chosen.extend(dl19[qid] for qid in sorted(dl19)[:200])
    return {term for query in chosen for term in tokens(query)}


def _partition_stats(lines, wanted):
    """Считает локальные df и длины; Spark суммирует результаты разделов."""
    df = collections.Counter()
    n_docs = total_len = 0
    for line in lines:
        _, separator, text = line.partition("\t")
        if not separator:
            continue
        doc_terms = tokens(text)
        n_docs += 1
        total_len += len(doc_terms)
        df.update(set(doc_terms) & wanted)
    yield "__docs__", n_docs
    yield "__tokens__", total_len
    yield from df.items()


def compute_stats(collection: str, wanted: set[str]) -> dict:
    """Проходит коллекцию Spark-задачами и возвращает статистики для BM25."""
    if not wanted:
        raise ValueError("Не найдены термины запросов для расчёта статистик")
    spark = (SparkSession.builder.master("local[2]")
             .appName("msmarco-corpus-stats")
             .config("spark.ui.enabled", "false")
             .getOrCreate())
    try:
        spark.sparkContext.setLogLevel("WARN")
        print("Spark считает df и длины пассажей по всей коллекции", flush=True)
        broadcast = spark.sparkContext.broadcast(wanted)
        counts = dict(
            spark.sparkContext.textFile(collection, minPartitions=4)
            .mapPartitions(lambda lines: _partition_stats(lines, broadcast.value))
            .reduceByKey(lambda a, b: a + b)
            .collect()
        )
    finally:
        spark.stop()
    n_docs = counts.pop("__docs__")
    total_len = counts.pop("__tokens__")
    if n_docs <= 0 or total_len <= 0:
        raise ValueError("Корпус MS MARCO пуст или не содержит токенов")
    return {"n_docs": n_docs, "avgdl": total_len / n_docs,
            "df": {term: counts.get(term, 0) for term in sorted(wanted)}}


def main(argv=None) -> int:
    """Загружает архив корпуса из S3 и публикует вычисленные статистики."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", default="dvc")
    args = parser.parse_args(argv)
    s3 = _s3()
    with tempfile.TemporaryDirectory(prefix="msmarco-corpus-") as temp_dir:
        paths = {}
        for name in ("collectionandqueries.tar.gz", "dl19-top1000.tsv.gz"):
            path = os.path.join(temp_dir, name)
            s3.download_file(args.bucket, f"msmarco/raw/{name}", path)
            paths[name] = path

        extracted = {}
        with tarfile.open(paths["collectionandqueries.tar.gz"]) as archive:
            for name in ("collection.tsv", "queries.dev.small.tsv"):
                member = next((item for item in archive.getmembers()
                               if os.path.basename(item.name) == name), None)
                if member is None:
                    raise ValueError(f"В архиве коллекции отсутствует {name}")
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError(f"Элемент {name} в архиве не является файлом")
                extracted[name] = os.path.join(temp_dir, name)
                with source, open(extracted[name], "wb") as destination:
                    shutil.copyfileobj(source, destination)

        wanted = query_terms(extracted["queries.dev.small.tsv"], paths["dl19-top1000.tsv.gz"])
        print(f"Терминов запросов: {len(wanted)}", flush=True)

        stats = compute_stats(extracted["collection.tsv"], wanted)
        if stats["n_docs"] != 8_841_823:
            raise ValueError(f"Неожиданное число документов в коллекции: {stats['n_docs']}")
        stats["source_etag"] = s3.head_object(Bucket=args.bucket, Key=SOURCE_KEY)["ETag"]
        stats["query_terms"] = len(wanted)
        destination = os.path.join(temp_dir, "stats.json")
        with open(destination, "w", encoding="utf-8") as file:
            json.dump(stats, file, sort_keys=True)
        s3.upload_file(destination, args.bucket, STATS_KEY)
        print(f"{STATS_KEY}: документов={stats['n_docs']}, avgdl={stats['avgdl']:.6f}, "
              f"терминов={stats['query_terms']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
