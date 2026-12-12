"""Парный bootstrap-интервал разницы метрик (95%), кластеризация по пользователю.

SPEC: «Сравнение парное по impression; 95% bootstrap-интервал разницы с кластеризацией
по пользователю». Ресемплинг — кластерами (пользователями), не отдельными impression,
чтобы учесть внутрипользовательскую корреляцию.
"""
from collections import defaultdict

import numpy as np


def bootstrap_paired_diff(pairs, n_iter: int = 1000, seed: int = 42, alpha: float = 0.05) -> dict:
    """95% bootstrap CI разницы mean(metric_a) - mean(metric_b).

    pairs: list[(user_id, metric_a, metric_b)] — парное сравнение по impression
    (для одного и того же impression метрики обеих моделей).

    Возвращает dict: mean_diff, ci_low, ci_high, n_users, n_impressions.
    """
    if not pairs:
        return {"point_diff": 0.0, "mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_users": 0, "n_impressions": 0}

    user_diffs: dict[str, list[float]] = defaultdict(list)
    for user_id, a, b in pairs:
        user_diffs[user_id].append(a - b)
    users = list(user_diffs.keys())
    n_users = len(users)

    rng = np.random.default_rng(seed)
    boot = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        sampled = rng.integers(0, n_users, size=n_users)
        vals = [d for idx in sampled for d in user_diffs[users[int(idx)]]]
        boot[i] = float(np.mean(vals))

    point = float(np.mean([a - b for _, a, b in pairs]))
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        # точечная оценка разницы (mean(a) - mean(b) на одних и тех же парах)
        "point_diff": point,
        # среднее bootstrap-реплик; для отчёта использовать point_diff
        "mean_diff": float(np.mean(boot)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_users": n_users,
        "n_impressions": len(pairs),
    }
