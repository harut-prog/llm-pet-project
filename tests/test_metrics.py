import pytest

from llmproject.metrics import mrr, ndcg_at_k


def test_ndcg_ideal_order_is_one():
    assert ndcg_at_k(["N1", "N2", "N3", "N4"], ["N1", "N2"], 10) == 1.0


def test_ndcg_reverse_order_is_less_than_one():
    assert ndcg_at_k(["N4", "N3", "N2", "N1"], ["N1", "N2"], 10) < 1.0


def test_ndcg_no_clicks_is_zero():
    assert ndcg_at_k(["N1", "N2"], [], 10) == 0.0


def test_ndcg_counts_relevant_documents_outside_candidate_list():
    score = ndcg_at_k(["N1", "N2"], ["N1"], 10, relevant_total=2)
    assert 0 < score < 1
    assert ndcg_at_k(["N1", "N2"], [], 10, relevant_total=1) == 0.0


def test_ndcg_respects_k():
    ranked = ["N1", "N2", "N3", "N4"]
    clicked = ["N1", "N4"]  # N4 на 4-й позиции
    assert ndcg_at_k(ranked, clicked, 3) < ndcg_at_k(ranked, clicked, 10)


def test_mrr_first_clicked_is_one():
    assert mrr(["N1", "N2", "N3"], ["N1"]) == 1.0


def test_mrr_multiple_clicks_is_mean():
    # clicked N1 (rank 1) и N3 (rank 3): (1/1 + 1/3) / 2
    assert mrr(["N1", "N2", "N3"], ["N1", "N3"]) == pytest.approx((1.0 + 1.0 / 3) / 2)


def test_mrr_no_clicks_is_zero():
    assert mrr(["N1", "N2"], []) == 0.0
