"""Reference implementation of the statistics of the paper, plus two it does not report (TOST, Nemenyi CD).

Seed margin delta as the 95th percentile of pairwise seed differences, Friedman omnibus test
against a permutation null (Holm correction across the three metrics is applied by the caller),
Kendall's W, Nemenyi critical difference, exact video bootstrap over all 35 multisets of the
four hidden-arm videos, and the equivalence test (TOST). Parameters (`permutation_iters`,
`permutation_seed`, `alpha`) come from `conf/defaults.yaml::auswertung.statistik`.
CLI: python -m frozen_backbones.eval.statistik [--messwerte <csv>] [--direction max|min]
"""

from __future__ import annotations

import argparse
import csv
import functools
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats as scipy_stats

from frozen_backbones.config import load_config
from frozen_backbones.eval.bootstrap import (  # noqa: F401 (re-export for callers)
    BootstrapResult,
    exact_video_bootstrap,
)


# 0. Config


@functools.lru_cache(maxsize=1)
def auswertung_config() -> dict:
    """`auswertung.statistik` of the frozen default config (no overlay, nothing persisted)."""
    cfg, _run_id, _run_dir = load_config(overlays=[], dotlist=[], persist=False)
    block = cfg.auswertung.statistik
    return {
        "permutation_iters": int(block.permutation_iters),
        "permutation_seed": int(block.permutation_seed),
        "alpha": float(block.alpha),
    }


# 1. Friedman by permutation


@dataclass
class FriedmanErgebnis:
    chi2_f: float  # Friedman statistic on the REAL data
    p_permutation: float
    n_permutationen: int
    n_videos: int
    k_modelle: int


def friedman_statistik(rang_matrix: np.ndarray) -> float:
    """Friedman `chi2_F` on an [N videos, k models] RANK matrix (rows already converted to ranks
    1..k; this function does not rank, see `friedman_permutation` for raw values).

    `chi2_F = 12N / (k(k+1)) * sum_j(R_j^2) - 3N(k+1)`, `R_j` = rank sum of model j over the
    N videos. If all videos give the same ordering, `chi2_F = N(k-1)`.
    """
    N, k = rang_matrix.shape
    rangsummen = rang_matrix.sum(axis=0)  # R_j = SUM (not mean) of the ranks over N blocks
    return float(12.0 / (N * k * (k + 1)) * np.sum(rangsummen**2) - 3.0 * N * (k + 1))


def friedman_permutation(
    werte: np.ndarray,
    direction: str = "max",
    n_iter: int | None = None,
    seed: int | None = None,
) -> FriedmanErgebnis:
    """Omnibus test against a permutation null: one random permutation of the k ranks per video,
    `permutation_iters` draws (default from `conf/defaults.yaml::auswertung.statistik`).

    `werte`: [N videos, k models] raw metric values, ranked per row here (`direction="max"`:
    higher value = better = rank 1; `"min"` for HD95). `p_permutation` = share of permutations
    with `chi2_F_perm >= chi2_F_real` (one-sided: the null is already "no structure").
    """
    cfg = auswertung_config()
    n_iter = cfg["permutation_iters"] if n_iter is None else n_iter
    seed = cfg["permutation_seed"] if seed is None else seed

    N, k = werte.shape
    # scipy rankdata gives the smallest value rank 1; for direction="max" the LARGEST value must get
    # rank 1, hence rank on `-werte`.
    rang_matrix = np.apply_along_axis(
        lambda row: scipy_stats.rankdata(-row if direction == "max" else row), 1, werte
    )
    chi2_echt = friedman_statistik(rang_matrix)

    rng = np.random.default_rng(seed)
    treffer = 0
    basis_ranks = np.arange(1, k + 1)
    for _ in range(n_iter):
        perm = np.stack([rng.permutation(basis_ranks) for _ in range(N)], axis=0)
        if friedman_statistik(perm) >= chi2_echt:
            treffer += 1
    p = (treffer + 1) / (n_iter + 1)  # +1/+1: a Monte-Carlo p must never be exactly 0

    return FriedmanErgebnis(chi2_f=chi2_echt, p_permutation=p, n_permutationen=n_iter, n_videos=N, k_modelle=k)


def kendall_w(chi2_f: float, n_videos: int, k_modelle: int) -> float:
    """Kendall's coefficient of concordance `W = chi2_F / (N (k-1))` (Kendall & Babington Smith 1939;
    Legendre 2005, eq. 3 without ties, since video scores are continuous).

    The Friedman statistic scaled to [0, 1]: 1 = all N videos order the k models alike, expectation
    under the permutation null 1/N. No new information over `chi2_F`, but readable.
    """
    return float(chi2_f / (n_videos * (k_modelle - 1)))


# 1b. Seed test: permutation of whole runs over backbone labels (exploratory)


@dataclass
class SeedPermutationErgebnis:
    f_echt: float  # F = MS between backbones / MS between seeds (within backbone), real assignment
    p_permutation: float
    n_permutationen: int
    n_laeufe: int
    k_modelle: int
    sd_zwischen: float  # SD of the backbone means (ddof 1)
    sd_innerhalb: float  # root of the mean seed variance per backbone (ddof 1)


def _f_einweg(werte: np.ndarray, codes: np.ndarray, k: int) -> float:
    n = werte.shape[0]
    summen = np.bincount(codes, weights=werte, minlength=k)
    zaehl = np.bincount(codes, minlength=k)
    mittel = summen / zaehl
    ss_zw = float(np.sum(zaehl * (mittel - werte.mean()) ** 2))
    ss_in = float(np.sum((werte - mittel[codes]) ** 2))
    return (ss_zw / (k - 1)) / (ss_in / (n - k))


def seed_permutation_f(
    werte: np.ndarray,
    gruppen: Sequence[str],
    n_iter: int | None = None,
    seed: int | None = None,
) -> SeedPermutationErgebnis:
    """Tests whether differences between backbones exceed those between seeds of the same backbone.

    Unit = trained head (one run = one seed of a backbone), `werte[i]` its four-video mean,
    `gruppen[i]` its backbone. Under the null "all backbones equal" the heads are exchangeable
    over backbone labels; the labels are permuted, the statistic is the one-way F (MS between /
    MS within), `p` one-sided = share of permutations with F >= F_real, Monte-Carlo floor 1/(n+1)
    as in `friedman_permutation`. The Friedman test on seed means cannot answer this, because a
    seed effect looks like a backbone effect there. Exploratory.
    """
    cfg = auswertung_config()
    n_iter = cfg["permutation_iters"] if n_iter is None else n_iter
    seed = cfg["permutation_seed"] if seed is None else seed
    werte = np.asarray(werte, dtype=float)
    namen, codes = np.unique(np.asarray(list(gruppen)), return_inverse=True)
    k = len(namen)
    n = werte.shape[0]
    if k < 2 or n <= k:
        raise ValueError(f"Seed-Test braucht >= 2 Backbones und mehr Läufe als Backbones (k={k}, n={n})")
    zaehl = np.bincount(codes, minlength=k)
    if (zaehl < 2).any():
        raise ValueError("Seed-Test braucht >= 2 Seeds je Backbone")
    f_echt = _f_einweg(werte, codes, k)
    rng = np.random.default_rng(seed)
    treffer = 0
    for _ in range(n_iter):
        if _f_einweg(werte, rng.permutation(codes), k) >= f_echt:
            treffer += 1
    p = (treffer + 1) / (n_iter + 1)
    mittel = np.bincount(codes, weights=werte, minlength=k) / zaehl
    varianzen = np.array([werte[codes == j].var(ddof=1) for j in range(k)])
    return SeedPermutationErgebnis(f_echt=float(f_echt), p_permutation=float(p), n_permutationen=int(n_iter),
                                   n_laeufe=int(n), k_modelle=int(k), sd_zwischen=float(np.std(mittel, ddof=1)),
                                   sd_innerhalb=float(np.sqrt(varianzen.mean())))


# 2. Nemenyi critical difference


def nemenyi_cd(k: int, N: int, alpha: float | None = None) -> float:
    """`CD = q_alpha * sqrt(k(k+1)/(6N))`; `q_alpha(k)` from `scipy.stats.studentized_range` (q/sqrt(2))."""
    alpha = auswertung_config()["alpha"] if alpha is None else alpha
    q = scipy_stats.studentized_range.ppf(1 - alpha, k, 1e7) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * N)))


# 3. Exact video bootstrap: thin wrapper around eval/bootstrap.py


def video_bootstrap_ci(video_scores: np.ndarray, alpha: float | None = None) -> BootstrapResult:
    """Wrapper so callers of `statistik.py` need not import `eval.bootstrap`; no logic of its own."""
    alpha = auswertung_config()["alpha"] if alpha is None else alpha
    return exact_video_bootstrap(video_scores, alpha=alpha)


# 4. Seed delta


def seed_delta(
    seed_werte: dict[str, dict[int, float]], perzentil: float = 95.0
) -> tuple[float, np.ndarray]:
    """Equivalence margin delta from seed replicates.

    `seed_werte`: {backbone: {seed: 4-video mean}} of ONE metric. Per backbone ALL pairs are formed
    (3 pairs for 3 seeds, not the 2 neighbours), `|delta_ij|` taken and `(delta, all |delta|)`
    returned; delta = the `perzentil`-th percentile (default 95) pooled over all backbones and
    seed pairs. `np.percentile` with default 'linear' interpolation does not land exactly on a data
    point; rank-based readings need `interpolation='lower'/'higher'`, which is deliberately not
    chosen here (see `seed_delta_sensitivitaet`).
    """
    alle_diffs: list[float] = []
    for backbone, je_seed in seed_werte.items():
        seeds = sorted(je_seed.keys())
        for i in range(len(seeds)):
            for j in range(i + 1, len(seeds)):
                alle_diffs.append(abs(je_seed[seeds[i]] - je_seed[seeds[j]]))
    arr = np.array(alle_diffs, dtype=float)
    if arr.size == 0:
        return float("nan"), arr
    # Interpolation "linear" (Hyndman-Fan type 7) is the registered reading; the neighbouring
    # readings are provided by `seed_delta_sensitivitaet`.
    return float(np.percentile(arr, perzentil, method="linear")), arr


def seed_delta_sensitivitaet(arr: np.ndarray, perzentil: float = 95.0) -> dict[str, float]:
    """The same margin under the rank-based readings, as a sensitivity row."""
    if arr.size == 0:
        return {}
    return {m: float(np.percentile(arr, perzentil, method=m)) for m in ("lower", "linear", "higher")}


# 5. Equivalence test (TOST)


@dataclass
class TostErgebnis:
    p_lower: float
    p_upper: float
    p_tost: float  # max(p_lower, p_upper): H0 (non-equivalence) is rejected only if BOTH are small
    aequivalent: bool
    delta: float
    alpha: float


def tost(diffs: np.ndarray, delta: float, alpha: float | None = None) -> TostErgebnis:
    """Two one-sided t-tests (Lakens 2017) on paired differences `diffs` against the margin `+-delta`.

    `H0_lower: mean(diffs) <= -delta` (alternative "greater") and `H0_upper: mean(diffs) >= +delta`
    (alternative "less"); equivalent if BOTH are rejected, i.e. `p_tost = max(p_lower, p_upper) < alpha`.
    """
    alpha = auswertung_config()["alpha"] if alpha is None else alpha
    n = len(diffs)
    if n < 2:
        raise ValueError("[statistik] tost braucht mindestens zwei Differenzen (für eine Varianzschätzung).")
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n))
    df = n - 1
    if se == 0.0:
        # Degenerate case (all differences identical): p = 0 if |mean| < delta strictly, else p = 1;
        # no t-test dividing by zero.
        p_lower = 0.0 if mean > -delta else 1.0
        p_upper = 0.0 if mean < delta else 1.0
    else:
        t_lower = (mean - (-delta)) / se
        t_upper = (mean - delta) / se
        p_lower = float(scipy_stats.t.sf(t_lower, df))  # H0: mean <= -delta, alternative: >
        p_upper = float(scipy_stats.t.cdf(t_upper, df))  # H0: mean >= +delta, alternative: <
    p_tost = max(p_lower, p_upper)
    return TostErgebnis(
        p_lower=p_lower, p_upper=p_upper, p_tost=p_tost, aequivalent=p_tost < alpha,
        delta=delta, alpha=alpha,
    )


# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--messwerte", default=None,
        help="CSV, rows = models (column 'modell'), other columns = video scores of one metric.",
    )
    parser.add_argument("--direction", default="max", choices=["max", "min"])
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    cfg = auswertung_config()
    print(f"auswertung-Config: {cfg}")

    if not args.messwerte or not Path(args.messwerte).exists():
        print("Keine --messwerte-Datei angegeben oder nicht gefunden — n/a "
              "(dieses Skript ist ein Gerüst, s. Moduldoc).")
        return 0

    with open(args.messwerte, newline="", encoding="utf-8") as fh:
        zeilen = list(csv.reader(fh))
    kopf, daten = zeilen[0], zeilen[1:]
    spalte_modell = kopf.index("modell")
    modelle = [z[spalte_modell] for z in daten]
    werte = np.array([[float(x) for i, x in enumerate(z) if i != spalte_modell] for z in daten])
    N, k = werte.shape[1], werte.shape[0]  # N videos (columns), k models (rows)
    erg = friedman_permutation(werte.T, direction=args.direction)
    print(f"Friedman-Permutation: chi2_F={erg.chi2_f:.3f}, p={erg.p_permutation:.5f} "
          f"({erg.n_permutationen} Ziehungen, N={erg.n_videos}, k={erg.k_modelle})")
    cd = nemenyi_cd(k, N)
    print(f"Nemenyi CD (k={k}, N={N}, alpha={cfg['alpha']}): {cd:.2f}")

    for i, modell in enumerate(modelle):
        res = video_bootstrap_ci(werte[i], alpha=cfg["alpha"])
        print(f"  {modell}: point={res.point:.4f} CI=[{res.lo:.4f}, {res.hi:.4f}] "
              f"({res.n_multisets} Multimengen)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
