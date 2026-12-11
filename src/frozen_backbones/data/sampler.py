"""Repeat-factor sampling in the sampler, not in the loss (Detectron2 semantics: floor + Bernoulli(frac) per epoch)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np


def repeat_factors(class_sets: Sequence[set[int]], t: float) -> np.ndarray:
    """Per-image repeat factor: max over the image's classes of r_c = max(1, sqrt(t / f_c)).

    f_c is the fraction of images containing class c; images without classes get 1.0."""
    n = len(class_sets)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)

    counts: dict = {}
    for classes in class_sets:
        for c in classes:
            counts[c] = counts.get(c, 0) + 1

    r_c = {c: max(1.0, float(np.sqrt(t / (count / n)))) for c, count in counts.items()}

    factors = np.ones(n, dtype=np.float64)
    for i, classes in enumerate(class_sets):
        if classes:
            factors[i] = max(r_c[c] for c in classes)
    return factors


class RepeatFactorSampler:
    """Infinite sampler with per-epoch stochastic rounding of the repeat factors.

    Each epoch draws from `np.random.default_rng(seed + epoch)`, so the index sequence is a pure
    function of `(seed, epoch)` and the instance `rng` is never read. `resume_from_index` skips that
    many indices on the first `__iter__`, so `seen_images` is the only resume anchor.

    Limits: with `num_workers > 0` the DataLoader prefetches indices, so a resume can redraw up to
    `num_workers * prefetch_factor * batch_size` images (none are skipped; counters are unaffected).
    The augmentation RNG is not persisted either and restarts from `run.seed`.
    """

    def __init__(
        self,
        factors: np.ndarray,
        rng: np.random.Generator,
        seed: int,
        resume_from_index: int = 0,
    ):
        self.factors = np.asarray(factors, dtype=np.float64)
        self.rng = rng
        self.seed = int(seed)
        self.resume_from_index = int(resume_from_index)

    def _epoch_indices(self, epoch_rng: np.random.Generator) -> np.ndarray:
        floors = np.floor(self.factors)
        fracs = self.factors - floors
        bernoulli = epoch_rng.uniform(size=self.factors.shape[0]) < fracs
        counts = (floors + bernoulli).astype(np.int64)
        counts = np.maximum(counts, 1)  # every image at least once per epoch
        indices = np.repeat(np.arange(self.factors.shape[0]), counts)
        epoch_rng.shuffle(indices)
        return indices

    def __iter__(self) -> Iterator[int]:
        epoch = 0
        remaining_skip = self.resume_from_index
        while True:
            epoch_rng = np.random.default_rng(self.seed + epoch)
            indices = self._epoch_indices(epoch_rng)
            if remaining_skip > 0:
                if remaining_skip >= len(indices):
                    remaining_skip -= len(indices)
                    epoch += 1
                    continue
                indices = indices[remaining_skip:]
                remaining_skip = 0
            for idx in indices:
                yield int(idx)
            epoch += 1


def _classes_in_mask(args: tuple[str, str, str]) -> set[int]:
    """Set of classes present in one mask frame (presence per palette key only, no instance split).

    `args = (video, frame_id, mask_path)` is one tuple for `Pool.map`; the mask is read as PNG via cv2 (BGR).
    """
    _video, _frame_id, mask_path = args

    import cv2

    from frozen_backbones.annotations.masks import PHAKIR_COLOR_TO_CLASS

    bgr = cv2.imread(mask_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read mask: {mask_path}")
    # Index BGR directly (R is channel 2, G channel 1) instead of converting to RGB.
    r_channel, g_channel, b_channel = bgr[:, :, 2], bgr[:, :, 1], bgr[:, :, 0]

    present: set[int] = set()
    for (cr, cg), cid in PHAKIR_COLOR_TO_CLASS.items():
        match = (r_channel == cr) & (g_channel == cg)
        if cr == 0 and cg == 0:
            # Clip applicator: palette (R=0,G=0) collides with the background; only B>0 marks the
            # instance (same rule as decode_instance_masks).
            match &= b_channel > 0
        if match.any():
            present.add(cid)
    return present


def class_sets_cache_key(records: Sequence, decoding: str) -> str:
    """Cache key: SHA-256 over the sorted (video, frame_id) list plus the decoding mode."""
    payload = sorted((r.video, r.frame_id) for r in records)
    key_source = json.dumps([decoding, payload], ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(key_source).hexdigest()


def _pool_worker_init() -> None:
    """Pool initializer: one OpenCV thread per worker process."""
    import cv2

    cv2.setNumThreads(1)


def build_class_sets(
    records: Sequence,
    cache_path: str | Path | None = None,
    num_workers: int = 0,
) -> list[set[int]]:
    """Class sets per image (full mask scan), optionally cached as JSON.

    `records` needs `.video`, `.frame_id`, `.mask_path`. A cache hit requires the same frame list in
    the same order (hash stored in the file).
    """
    key_source = json.dumps([(r.video, r.frame_id) for r in records], ensure_ascii=False).encode("utf-8")
    cache_key = hashlib.sha256(key_source).hexdigest()

    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.is_file():
            with open(cache_path, encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("key") == cache_key:
                return [set(x) for x in cached["class_sets"]]

    mask_args = [(r.video, r.frame_id, r.mask_path) for r in records]

    if num_workers and num_workers > 1:
        from multiprocessing import Pool

        with Pool(num_workers, initializer=_pool_worker_init) as pool:
            class_sets = pool.map(_classes_in_mask, mask_args)
    else:
        class_sets = [_classes_in_mask(a) for a in mask_args]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump({"key": cache_key, "class_sets": [sorted(s) for s in class_sets]}, f)

    return class_sets
