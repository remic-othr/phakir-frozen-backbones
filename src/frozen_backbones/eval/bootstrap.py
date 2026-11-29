"""Exact video bootstrap (percentile CI over the full multinomial distribution of resampling
with replacement) plus a Monte-Carlo variant for cross-checking.

The set of resample multisets is finite (`C(2n-1, n)`; n=4 hidden-arm videos -> 35), so it is
enumerated exactly (`exact_video_bootstrap`); `monte_carlo_video_bootstrap` is for tests only.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class BootstrapResult:
    lo: float
    hi: float
    point: float
    n_multisets: int
    weights_sum: float
    # Statistic values of all multisets and their weights (for plotting the exact distribution).
    values: np.ndarray | None = None
    weights: np.ndarray | None = None


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted percentile (inverse CDF, `side='left'`); `weights` must sum to 1 (not renormalized)."""
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, q, side="left"))
    idx = min(idx, len(v) - 1)
    return float(v[idx])


def exact_video_bootstrap(
    video_scores: np.ndarray, alpha: float = 0.05, statistic=np.mean
) -> BootstrapResult:
    """Enumerate all resample multisets of size n from n videos (with replacement).

    The weight of a multiset is the multinomial coefficient divided by n^n
    (`n! / prod(c_i!) / n^n` for multiplicities `c_i`), i.e. its exact probability mass.
    `point` is the statistic on the unresampled `video_scores`; `lo`/`hi` are the weighted
    `alpha/2` and `1-alpha/2` percentiles over all multisets.
    """
    n = len(video_scores)
    if n == 0:
        raise ValueError("[bootstrap] video_scores is empty")

    values: list[float] = []
    weights: list[float] = []
    n_fact = math.factorial(n)
    n_pow_n = float(n) ** n

    for multiset in itertools.combinations_with_replacement(range(n), n):
        counts: dict[int, int] = {}
        for idx in multiset:
            counts[idx] = counts.get(idx, 0) + 1
        denom = 1
        for c in counts.values():
            denom *= math.factorial(c)
        weight = (n_fact / denom) / n_pow_n

        resample = video_scores[list(multiset)]
        values.append(float(statistic(resample)))
        weights.append(weight)

    values_arr = np.array(values)
    weights_arr = np.array(weights)
    weights_sum = float(weights_arr.sum())

    lo = _weighted_percentile(values_arr, weights_arr, alpha / 2)
    hi = _weighted_percentile(values_arr, weights_arr, 1 - alpha / 2)
    point = float(statistic(video_scores))

    return BootstrapResult(
        lo=lo, hi=hi, point=point, n_multisets=len(values), weights_sum=weights_sum,
        values=values_arr, weights=weights_arr,
    )


def monte_carlo_video_bootstrap(
    video_scores: np.ndarray, b: int = 200_000, seed: int = 0, alpha: float = 0.05, statistic=np.mean
) -> BootstrapResult:
    """Monte-Carlo cross-check of `exact_video_bootstrap` (tests only). Each of the `b` draws has
    weight `1/b`; the same `_weighted_percentile` keeps the percentile convention identical."""
    n = len(video_scores)
    rng = np.random.default_rng(seed)
    values = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, size=n)
        values[i] = statistic(video_scores[idx])

    weights = np.full(b, 1.0 / b)
    lo = _weighted_percentile(values, weights, alpha / 2)
    hi = _weighted_percentile(values, weights, 1 - alpha / 2)
    point = float(statistic(video_scores))

    return BootstrapResult(lo=lo, hi=hi, point=point, n_multisets=b, weights_sum=float(weights.sum()))
