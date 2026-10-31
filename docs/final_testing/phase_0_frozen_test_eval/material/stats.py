"""
Statistics for the final test report.

person_bootstrap_ci   95% CI of a per-query success rate (e.g. rank-1 hits), resampling PEOPLE, not queries,
                      because the 8 CCTV queries of one person are correlated.
mcnemar_exact         paired exact test between two systems on the same queries (e.g. fused vs best single branch).

Target location: model/visagetrace/eval/stats.py
"""

from math import comb

import numpy as np


def person_bootstrap_ci(hits, person_ids, n_boot=5000, alpha=0.05, seed=0):
    """hits: 0/1 per query; person_ids: person of each query. Returns (mean, lo, hi)."""
    hits, person_ids = np.asarray(hits, float), np.asarray(person_ids)
    people = np.unique(person_ids)
    per_person = {p: hits[person_ids == p] for p in people}
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        sample = rng.choice(people, size=len(people), replace=True)
        stats[b] = np.concatenate([per_person[p] for p in sample]).mean()
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(hits.mean()), float(lo), float(hi)


def mcnemar_exact(hits_a, hits_b):
    """Exact two-sided McNemar test. Returns counts and p-value."""
    a, b = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    n01 = int((~a & b).sum())     # A wrong, B right
    n10 = int((a & ~b).sum())     # A right, B wrong
    n = n01 + n10
    if n == 0:
        return {"a_only": n10, "b_only": n01, "p_value": 1.0}
    k = min(n01, n10)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return {"a_only": n10, "b_only": n01, "p_value": float(min(1.0, 2 * p))}
