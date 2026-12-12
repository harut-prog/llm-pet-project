import numpy as np

from llmproject.bootstrap import bootstrap_paired_diff


def test_bootstrap_ci_and_counts():
    rng = np.random.default_rng(0)
    pairs = []
    for u in range(20):
        for _ in range(5):
            a = 0.5 + rng.normal(0, 0.05)
            b = 0.4 + rng.normal(0, 0.05)
            pairs.append((f"u{u}", float(a), float(b)))

    res = bootstrap_paired_diff(pairs, n_iter=500, seed=42)
    assert res["n_users"] == 20
    assert res["n_impressions"] == 100
    assert res["ci_low"] < res["mean_diff"] < res["ci_high"]
    assert res["ci_low"] > 0  # модель A явно лучше B


def test_bootstrap_empty():
    res = bootstrap_paired_diff([])
    assert res["n_impressions"] == 0
    assert res["mean_diff"] == 0.0
