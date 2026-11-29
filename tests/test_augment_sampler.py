"""Augmentation and sampler: crop equals training resolution, masks and labels stay consistent, empty frames r=1, RFS factors by hand.

Fully synthetic; no PhaKIR files needed.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from frozen_backbones.data.augment import ScaleJitterCrop
from frozen_backbones.data.index import FrameRecord
from frozen_backbones.data.sampler import RepeatFactorSampler, build_class_sets, repeat_factors


# ─── ScaleJitterCrop ─────────────────────────────────────────────────────────


def _make_synthetic_frame(h0=1080, w0=1920, boxes=()):
    """Synthetic image plus instance masks; `boxes` is a list of (y0,y1,x0,x1,label)."""
    image = np.random.default_rng(0).integers(0, 255, size=(h0, w0, 3), dtype=np.uint8)
    masks = []
    labels = []
    for y0, y1, x0, x1, label in boxes:
        m = np.zeros((h0, w0), dtype=bool)
        m[y0:y1, x0:x1] = True
        masks.append(m)
        labels.append(label)
    masks_arr = np.stack(masks, axis=0) if masks else np.zeros((0, h0, w0), dtype=bool)
    labels_arr = np.array(labels, dtype=np.int64)
    return image, masks_arr, labels_arr


@pytest.mark.parametrize("train_res", [(504, 896), (574, 1022), (576, 1024), (288, 512)])
def test_crop_always_returns_train_res(train_res):
    image, masks, labels = _make_synthetic_frame(boxes=[(100, 400, 100, 400, 3)])
    rng = np.random.default_rng(42)
    aug = ScaleJitterCrop(train_res=train_res, scale_range=(0.5, 2.0), hflip_p=0.0, rng=rng)

    for _ in range(20):
        out_image, out_masks, out_labels = aug(image, masks.copy(), labels.copy())
        assert out_image.shape[:2] == tuple(train_res)
        if out_masks.shape[0]:
            assert out_masks.shape[1:] == tuple(train_res)


@pytest.mark.parametrize("train_res", [(504, 896), (574, 1022), (576, 1024)])
@pytest.mark.parametrize("s", [1.0, 1.5, 2.0])
def test_scale_ge_one_branch_has_no_zero_padding_border(train_res, s):
    """For scale >= 1 the crop branch is taken and never the padding branch, even with two independent non-16:9 base factors.

    Padding is only expected for scale < 1 and is not tested here.
    """
    rng_img = np.random.default_rng(0)
    h0, w0 = 1080, 1920
    image = rng_img.integers(1, 256, size=(h0, w0, 3), dtype=np.uint8)
    masks = np.zeros((0, h0, w0), dtype=bool)
    labels = np.zeros((0,), dtype=np.int64)

    rng = np.random.default_rng(11)
    aug = ScaleJitterCrop(train_res=train_res, scale_range=(s, s), hflip_p=0.0, rng=rng)

    for _ in range(10):
        out_image, _, _ = aug(image, masks.copy(), labels.copy())
        assert out_image.shape[:2] == tuple(train_res)
        assert int(out_image.min()) > 0, (
            f"train_res={train_res}, s={s}: 0-Pixel im s>=1-Zweig gefunden — das ist "
            f"der Nullrand-Fehler, den die Dekodierregel fuer diesen Zweig ausschliesst."
        )


def test_masks_and_labels_stay_consistent_and_non_empty_after_crop():
    image, masks, labels = _make_synthetic_frame(
        boxes=[(0, 50, 0, 50, 1), (1000, 1079, 1800, 1919, 2), (500, 600, 900, 1000, 3)]
    )
    rng = np.random.default_rng(7)
    aug = ScaleJitterCrop(train_res=(504, 896), scale_range=(0.5, 2.0), hflip_p=0.5, rng=rng)

    for _ in range(50):
        out_image, out_masks, out_labels = aug(image, masks.copy(), labels.copy())
        assert out_masks.shape[0] == out_labels.shape[0]
        if out_masks.shape[0]:
            any_per_mask = out_masks.reshape(out_masks.shape[0], -1).any(axis=1)
            assert bool(any_per_mask.all())


def test_empty_instances_dataset_stays_empty_after_crop():
    image, masks, labels = _make_synthetic_frame(boxes=())
    rng = np.random.default_rng(1)
    aug = ScaleJitterCrop(train_res=(504, 896), scale_range=(0.5, 2.0), hflip_p=0.5, rng=rng)

    out_image, out_masks, out_labels = aug(image, masks, labels)
    assert out_masks.shape == (0, 504, 896)
    assert out_labels.shape == (0,)


def test_scale_jitter_crop_is_deterministic_given_fresh_seeded_rng():
    image, masks, labels = _make_synthetic_frame(boxes=[(200, 600, 200, 700, 5)])

    aug1 = ScaleJitterCrop(train_res=(504, 896), scale_range=(0.5, 2.0), hflip_p=0.5, rng=np.random.default_rng(123))
    aug2 = ScaleJitterCrop(train_res=(504, 896), scale_range=(0.5, 2.0), hflip_p=0.5, rng=np.random.default_rng(123))

    out1 = aug1(image, masks.copy(), labels.copy())
    out2 = aug2(image, masks.copy(), labels.copy())

    np.testing.assert_array_equal(out1[0], out2[0])
    np.testing.assert_array_equal(out1[1], out2[1])
    np.testing.assert_array_equal(out1[2], out2[2])


def test_color_jitter_default_off_is_a_no_op():
    image, masks, labels = _make_synthetic_frame(boxes=())
    rng = np.random.default_rng(3)
    aug = ScaleJitterCrop(train_res=(504, 896), scale_range=(1.0, 1.0), hflip_p=0.0, rng=rng)
    assert aug.color_jitter is None
    # Kein Fehler, keine Anwendung — reiner Smoke-Test der Default-Interface-Wahl.
    aug(image, masks, labels)


# ─── repeat_factors — RFS per Hand nachgerechnet ────────────────────────────


def test_repeat_factors_hand_computed_toy_table():
    # 4 Bilder: Klasse 1 in 2/4, Klasse 2 in 1/4, ein leeres Bild.
    class_sets = [{1}, {1}, {2}, set()]
    t = 0.5

    factors = repeat_factors(class_sets, t)

    f_1 = 2 / 4
    f_2 = 1 / 4
    r_1 = max(1.0, np.sqrt(t / f_1))  # sqrt(0.5/0.5) = 1.0 -> r_1 = 1.0
    r_2 = max(1.0, np.sqrt(t / f_2))  # sqrt(0.5/0.25) = sqrt(2) ≈ 1.41421356

    expected = np.array([r_1, r_1, r_2, 1.0])
    np.testing.assert_allclose(factors, expected, rtol=1e-9)
    assert np.isclose(factors[2], np.sqrt(2.0))


def test_repeat_factors_empty_frame_always_gets_factor_one():
    class_sets = [{1}, {1}, {1}, set(), set()]
    factors = repeat_factors(class_sets, t=0.9)  # hoher t -> hohe r_1
    assert factors[3] == 1.0
    assert factors[4] == 1.0
    assert factors[0] > 1.0  # Klasse 1 ist selten (3/5 < t), r_1 > 1


def test_repeat_factors_multi_class_image_takes_max_over_present_classes():
    class_sets = [{1}, {2}, {1, 2}]
    t = 0.5
    factors = repeat_factors(class_sets, t)
    f_1 = 2 / 3  # Bilder 0 und 2
    f_2 = 2 / 3  # Bilder 1 und 2
    r_1 = max(1.0, np.sqrt(t / f_1))
    r_2 = max(1.0, np.sqrt(t / f_2))
    assert np.isclose(factors[2], max(r_1, r_2))


def test_repeat_factors_empty_input_returns_empty_array():
    factors = repeat_factors([], t=0.5)
    assert factors.shape == (0,)


# ─── RepeatFactorSampler — Determinismus ────────────────────────────────────


def test_sampler_is_deterministic_for_same_seed():
    factors = np.array([1.0, 2.5, 1.0, 3.2])
    s1 = RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=99)
    s2 = RepeatFactorSampler(factors, rng=np.random.default_rng(1), seed=99)  # anderer rng, gleicher seed

    it1 = iter(s1)
    it2 = iter(s2)
    draws1 = [next(it1) for _ in range(200)]
    draws2 = [next(it2) for _ in range(200)]
    assert draws1 == draws2


def test_sampler_differs_for_different_seed():
    factors = np.array([1.0, 2.5, 1.0, 3.2])
    s1 = RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=1)
    s2 = RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=2)

    draws1 = [x for x, _ in zip(iter(s1), range(200))]
    draws2 = [x for x, _ in zip(iter(s2), range(200))]
    assert draws1 != draws2


def test_sampler_every_image_appears_at_least_once_per_epoch():
    factors = np.array([1.0, 0.3, 5.0])  # Faktoren < 1 kommen bei RFS nicht vor,
    # aber der Sampler MUSS auch dann jedes Bild mindestens einmal ziehen (floor+Bernoulli,
    # max(...,1)-Floor in der Implementierung).
    sampler = RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=5)
    epoch_indices = sampler._epoch_indices(np.random.default_rng(5))
    assert set(epoch_indices.tolist()) == {0, 1, 2}


def test_sampler_average_repeat_count_converges_to_factor():
    factors = np.array([1.0, 3.0])
    sampler = RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=0)

    counts = np.zeros(2)
    n_epochs = 500
    for epoch in range(n_epochs):
        epoch_rng = np.random.default_rng(0 + epoch)
        idx = sampler._epoch_indices(epoch_rng)
        counts[0] += np.sum(idx == 0)
        counts[1] += np.sum(idx == 1)

    avg = counts / n_epochs
    np.testing.assert_allclose(avg, factors, atol=0.15)


# ─── build_class_sets — synthetischer Maskenscan ────────────────────────────


def _write_synthetic_mask_png(path, instances):
    """instances: list of (r, g, b); b is the instance id (>0), (r,g) the palette key."""
    h, w = 64, 64
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    step = h // max(1, len(instances))
    for i, (r, g, b) in enumerate(instances):
        y0, y1 = i * step, (i + 1) * step
        rgb[y0:y1, :, 0] = r
        rgb[y0:y1, :, 1] = g
        rgb[y0:y1, :, 2] = b
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), bgr)


def test_build_class_sets_reads_real_palette_from_disk(tmp_path):
    # Grasper: (255,130) -> class_id 9; Trocar-Tip: (153,102) -> class_id 19.
    mask_a = tmp_path / "frame_a.png"
    mask_b = tmp_path / "frame_b.png"
    _write_synthetic_mask_png(mask_a, [(255, 130, 1)])
    _write_synthetic_mask_png(mask_b, [(255, 130, 1), (153, 102, 1)])

    records = [
        FrameRecord(video="video_11", frame_id="frame_a", image_path=str(mask_a), mask_path=str(mask_a)),
        FrameRecord(video="video_11", frame_id="frame_b", image_path=str(mask_b), mask_path=str(mask_b)),
    ]

    class_sets = build_class_sets(records, cache_path=None)
    assert class_sets[0] == {9}
    assert class_sets[1] == {9, 19}


def test_build_class_sets_cache_roundtrip(tmp_path):
    mask_a = tmp_path / "frame_a.png"
    _write_synthetic_mask_png(mask_a, [(255, 130, 1)])
    records = [FrameRecord(video="video_11", frame_id="frame_a", image_path=str(mask_a), mask_path=str(mask_a))]
    cache_path = tmp_path / "class_sets.json"

    first = build_class_sets(records, cache_path=cache_path)
    assert cache_path.is_file()
    second = build_class_sets(records, cache_path=cache_path)  # Cache-Treffer
    assert first == second == [{9}]
