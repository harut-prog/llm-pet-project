import math


def ndcg_at_k(
    ranked_ids: list[str], clicked_ids: list[str], k: int, relevant_total: int | None = None
) -> float:
    """Binary NDCG@K; relevant_total includes relevant IDs outside the candidate list when known."""
    clicked = set(clicked_ids)
    dcg = sum(
        1.0 / math.log2(i + 2)
        for i, item in enumerate(ranked_ids[:k])
        if item in clicked
    )
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(relevant_total if relevant_total is not None else len(clicked), k)))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def mrr(ranked_ids: list[str], clicked_ids: list[str]) -> float:
    """MRR одного impression: среднее 1/rank по всем clicked items."""
    clicked = set(clicked_ids)
    reciprocal_ranks = [
        1.0 / (i + 1)
        for i, item in enumerate(ranked_ids)
        if item in clicked
    ]
    if not reciprocal_ranks:
        return 0.0
    return sum(reciprocal_ranks) / len(reciprocal_ranks)


def ndcg_graded_at_k(ranked_ids: list[str], grades: dict[str, int], k: int) -> float:
    """Graded NDCG@k (TREC): gain = 2^rel - 1, IDCG по всем оценённым документам.

    Для DL19 оценки 0..3; бинарный ndcg_at_k для них не сравним с литературой.
    """
    dcg = sum(
        (2 ** grades.get(item, 0) - 1) / math.log2(i + 2)
        for i, item in enumerate(ranked_ids[:k])
        if grades.get(item, 0) > 0
    )
    ideal = sorted((2 ** g - 1 for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum(gain / math.log2(i + 2) for i, gain in enumerate(ideal))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg
