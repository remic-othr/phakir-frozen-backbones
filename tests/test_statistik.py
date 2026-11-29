"""Short hand-computed tests for `frozen_backbones.eval.statistik`.

No data access; plain numbers.
"""

from __future__ import annotations

import numpy as np
import pytest

from frozen_backbones.eval.statistik import (
    friedman_permutation,
    friedman_statistik,
    kendall_w,
    nemenyi_cd,
    seed_delta,
    seed_permutation_f,
    tost,
    video_bootstrap_ci,
)


def test_kendall_w_perfekte_uebereinstimmung_ist_eins():
    # N = 4 Videos, k = 16: chi2_F = N(k-1) = 60 bei identischer Rangfolge -> W = 1
    assert kendall_w(60.0, 4, 16) == pytest.approx(1.0)
    assert kendall_w(49.5, 4, 16) == pytest.approx(0.825)


def test_kendall_w_passt_zur_friedman_statistik():
    rng = np.random.default_rng(3)
    werte = rng.normal(size=(4, 16))
    fr = friedman_permutation(werte, n_iter=50, seed=0)
    w = kendall_w(fr.chi2_f, fr.n_videos, fr.k_modelle)
    assert 0.0 <= w <= 1.0
    assert w * fr.n_videos * (fr.k_modelle - 1) == pytest.approx(fr.chi2_f)


def test_seed_permutation_f_trennbare_backbones_p_klein():
    # 4 Backbones x 3 Seeds, Backbone-Mittel 0.1 auseinander, Seed-Rauschen 0.001
    rng = np.random.default_rng(0)
    gruppen = [f"bb{j}" for j in range(4) for _ in range(3)]
    werte = np.array([0.1 * j for j in range(4) for _ in range(3)]) + rng.normal(scale=1e-3, size=12)
    erg = seed_permutation_f(werte, gruppen, n_iter=2000, seed=0)
    assert erg.n_laeufe == 12 and erg.k_modelle == 4
    assert erg.f_echt > 100
    assert erg.p_permutation <= 2 / 2001
    assert erg.sd_zwischen > 10 * erg.sd_innerhalb


def test_seed_permutation_f_gleiche_backbones_kein_signal():
    rng = np.random.default_rng(1)
    gruppen = [f"bb{j}" for j in range(6) for _ in range(3)]
    werte = rng.normal(size=18)
    erg = seed_permutation_f(werte, gruppen, n_iter=2000, seed=0)
    assert erg.p_permutation > 0.05


def test_seed_permutation_f_braucht_zwei_seeds_je_backbone():
    with pytest.raises(ValueError):
        seed_permutation_f(np.array([0.1, 0.2, 0.3]), ["a", "a", "b"], n_iter=10, seed=0)


def test_friedman_statistik_perfekte_uebereinstimmung():
    """Friedman statistic is maximal when all blocks agree: chi2_F = N(k-1) = 4 * 12 = 48 at df = 12 (N=4, k=13)."""
    N, k = 4, 13
    rang_matrix = np.tile(np.arange(1, k + 1), (N, 1))
    chi2 = friedman_statistik(rang_matrix)
    assert chi2 == pytest.approx(48.0, abs=1e-9)
    assert chi2 == pytest.approx(N * (k - 1), abs=1e-9)


def test_friedman_permutation_p_klein_bei_perfekter_uebereinstimmung():
    """Perfect agreement over four videos is very unlikely under the permutation null; checked coarsely with a small n_iter."""
    N, k = 4, 6
    werte = np.tile(np.arange(k, 0, -1), (N, 1)).astype(float)  # jedes Video: Modell 1 bester
    erg = friedman_permutation(werte, direction="max", n_iter=2000, seed=0)
    assert erg.chi2_f == pytest.approx(N * (k - 1), abs=1e-9)
    assert erg.p_permutation < 0.01


def test_friedman_permutation_reine_zufallsdaten_kein_signal():
    """Independent random values per video must not reject the permutation null."""
    rng = np.random.default_rng(42)
    werte = rng.normal(size=(4, 6))
    erg = friedman_permutation(werte, direction="max", n_iter=2000, seed=1)
    assert erg.p_permutation > 0.05


def test_nemenyi_cd_k18_n4():
    """CD = 3.4887 * sqrt(18*19 / (6*4)) = 13.17."""
    cd = nemenyi_cd(k=18, N=4, alpha=0.05)
    assert cd == pytest.approx(13.17, abs=0.02)


def test_nemenyi_cd_k13_n4_historisch():
    """k=13, N=4 gives CD = 9.12."""
    cd = nemenyi_cd(k=13, N=4, alpha=0.05)
    assert cd == pytest.approx(9.12, abs=0.02)


def test_video_bootstrap_ci_ist_der_eval_bootstrap_wrapper():
    """Thin wrapper: the point estimate equals the mean of the input."""
    scores = np.array([0.10, 0.22, 0.31, 0.15])
    res = video_bootstrap_ci(scores, alpha=0.05)
    assert res.point == pytest.approx(float(np.mean(scores)))
    assert res.lo <= res.point <= res.hi


def test_seed_delta_drei_paare_bei_drei_seeds():
    """Three seeds give C(3,2)=3 pairs per model, not 3-1=2 adjacent differences."""
    seed_werte = {"modell_a": {1: 0.10, 2: 0.14, 3: 0.09}}
    delta, alle = seed_delta(seed_werte, perzentil=95.0)
    assert alle.shape == (3,)
    erwartet = sorted([abs(0.10 - 0.14), abs(0.10 - 0.09), abs(0.14 - 0.09)])
    assert sorted(alle.tolist()) == pytest.approx(erwartet)
    assert delta == pytest.approx(np.percentile(alle, 95.0))


def test_seed_delta_leer_ist_nan_nicht_absturz():
    delta, alle = seed_delta({}, perzentil=95.0)
    assert alle.size == 0
    assert np.isnan(delta)


def test_tost_aequivalent_bei_kleiner_streuung_grosser_marge():
    diffs = np.array([0.001, -0.001, 0.002, -0.002])
    erg = tost(diffs, delta=0.05, alpha=0.05)
    assert erg.aequivalent is True


def test_tost_nicht_aequivalent_bei_grosser_differenz():
    diffs = np.array([0.50, 0.55, 0.48, 0.52])
    erg = tost(diffs, delta=0.01, alpha=0.05)
    assert erg.aequivalent is False
