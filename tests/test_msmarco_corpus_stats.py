import json

from llmproject.msmarco_bm25 import build
from llmproject.msmarco_corpus_stats import _partition_stats


def test_precomputed_corpus_statistics_preserve_bm25_ranking(tmp_path):
    collection = tmp_path / "collection.tsv"
    candidates = tmp_path / "candidates.tsv"
    qrels = tmp_path / "qrels.tsv"
    direct = tmp_path / "direct.jsonl"
    precomputed = tmp_path / "precomputed.jsonl"

    collection.write_text("1\talpha beta\n2\talpha alpha\n3\tbeta gamma\n", encoding="utf-8")
    candidates.write_text(
        "q1\t1\talpha\talpha beta\nq1\t2\talpha\talpha alpha\n"
        "q2\t1\tbeta\talpha beta\nq2\t3\tbeta\tbeta gamma\n", encoding="utf-8",
    )
    qrels.write_text("q1 0 2 1\nq2 0 3 1\n", encoding="utf-8")

    totals = dict(_partition_stats(collection.read_text(encoding="utf-8").splitlines(),
                                   {"alpha", "beta"}))
    n_docs = totals.pop("__docs__")
    stats = {"n_docs": n_docs, "avgdl": totals.pop("__tokens__") / n_docs, "df": totals}

    expected = build(str(collection), str(candidates), str(qrels), str(direct), 2, 0, 2)
    actual = build("", str(candidates), str(qrels), str(precomputed), 2, 0, 2,
                   corpus_stats=stats)
    assert actual["ndcg_at_10"] == expected["ndcg_at_10"]
    assert [json.loads(line)["doc_ids"] for line in precomputed.read_text().splitlines()] == [
        json.loads(line)["doc_ids"] for line in direct.read_text().splitlines()
    ]
