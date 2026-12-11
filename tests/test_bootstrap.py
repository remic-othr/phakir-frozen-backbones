"""Exact video bootstrap against a Monte-Carlo cross-check.

Pure numbers, no data access.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from frozen_backbones.eval.bootstrap import exact_video_bootstrap, monte_carlo_video_bootstrap


N_VIDEOS = 6  # six Munich videos per fold


def test_exact_bootstrap_enumerates_462_multisets():
    """C(n+n-1, n) = C(11,6) = 462 for n=6."""
    scores = np.array([0.10, 0.22, 0.31, 0.15, 0.40, 0.05])
    result = exact_video_bootstrap(scores)
    expected_n = math.comb(N_VIDEOS + N_VIDEOS - 1, N_VIDEOS)
    assert expected_n == 462
    assert result.n_multisets == 462


def test_weight_sum_is_one():
    scores = np.array([0.10, 0.22, 0.31, 0.15, 0.40, 0.05])
    result = exact_video_bootstrap(scores)
    assert abs(result.weights_sum - 1.0) < 1e-12


def test_multiset_count_matches_manual_enumeration():
    """Cross-check the multiset count by enumerating combinations_with_replacement directly."""
    n_manual = sum(1 for _ in itertools.combinations_with_replacement(range(N_VIDEOS), N_VIDEOS))
    assert n_manual == 462


def test_constant_values_yield_degenerate_ci():
    """A constant array must give lo == hi == point == the constant."""
    const = 0.1234
    scores = np.full(N_VIDEOS, const)
    result = exact_video_bootstrap(scores)
    assert result.point == pytest.approx(const, abs=1e-12)
    assert result.lo == pytest.approx(const, abs=1e-12)
    assert result.hi == pytest.approx(const, abs=1e-12)


def test_monte_carlo_matches_exact_within_1e3():
    """Monte Carlo (b=200000, fixed seed) agrees with the exact solution within 1e-3."""
    rng = np.random.default_rng(20260909)
    scores = rng.uniform(0.05, 0.5, size=N_VIDEOS)

    exact = exact_video_bootstrap(scores)
    mc = monte_carlo_video_bootstrap(scores, b=200_000, seed=20260909)

    assert mc.point == pytest.approx(exact.point, abs=1e-12)
    assert abs(mc.lo - exact.lo) < 1e-3
    assert abs(mc.hi - exact.hi) < 1e-3


def test_monte_carlo_matches_exact_multiple_seeds():
    """The 1e-3 agreement holds across several score vectors."""
    master_rng = np.random.default_rng(1)
    for trial in range(5):
        scores = master_rng.uniform(0.0, 1.0, size=N_VIDEOS)
        exact = exact_video_bootstrap(scores)
        mc = monte_carlo_video_bootstrap(scores, b=200_000, seed=trial)
        assert abs(mc.lo - exact.lo) < 1e-3, f"trial={trial} lo"
        assert abs(mc.hi - exact.hi) < 1e-3, f"trial={trial} hi"


def test_point_is_statistic_on_unresampled_input():
    scores = np.array([0.10, 0.22, 0.31, 0.15, 0.40, 0.05])
    result = exact_video_bootstrap(scores)
    assert result.point == pytest.approx(float(np.mean(scores)))


def test_empty_input_raises():
    with pytest.raises(ValueError):
        exact_video_bootstrap(np.array([]))
