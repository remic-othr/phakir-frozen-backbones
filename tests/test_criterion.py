"""Loss: weighting, matching cost, sampling schemes, N=0."""

from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

import transformers.models.mask2former.modeling_mask2former as m2f  # noqa: E402

from frozen_backbones.models.criterion import BaselineCriterion  # noqa: E402
from frozen_backbones.tests_support import load_full_cfg  # noqa: E402


BATCH = 2
NUM_QUERIES = 100
NUM_CLASSES = 19
GRID = (36, 64)
GT_H, GT_W = 96, 160  # bewusst NICHT 36x64 — belegt, dass volle Aufloesung akzeptiert wird


@pytest.fixture(scope="module")
def cfg():
    return load_full_cfg()


def _fake_outputs(num_sets: int, requires_grad: bool = True):
    class_logits = [
        torch.randn(BATCH, NUM_QUERIES, NUM_CLASSES + 1, requires_grad=requires_grad)
        for _ in range(num_sets)
    ]
    mask_logits = [
        torch.randn(BATCH, NUM_QUERIES, *GRID, requires_grad=requires_grad)
        for _ in range(num_sets)
    ]
    return {"class_logits": class_logits, "mask_logits": mask_logits}


def _labels_with_instances(n_per_image):
    mask_labels = [torch.rand(n, GT_H, GT_W) for n in n_per_image]
    class_labels = [torch.randint(0, NUM_CLASSES, (n,)) for n in n_per_image]
    return mask_labels, class_labels


def test_matcher_cost_equals_loss_weights(cfg):
    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    assert criterion.matcher.cost_class == cfg.loss.matcher.cost_class
    assert criterion.matcher.cost_mask == cfg.loss.matcher.cost_mask
    assert criterion.matcher.cost_dice == cfg.loss.matcher.cost_dice
    assert criterion.matcher.cost_class == cfg.loss.class_weight
    assert criterion.matcher.cost_mask == cfg.loss.mask_weight
    assert criterion.matcher.cost_dice == cfg.loss.dice_weight


def test_matcher_matcher_cost_mismatch_raises(cfg):
    from omegaconf import OmegaConf

    bad_loss = OmegaConf.merge(cfg.loss, {"matcher": {"cost_class": 999.0}})
    with pytest.raises(ValueError):
        BaselineCriterion(bad_loss, NUM_CLASSES, cfg.head.deep_supervision)


def test_empty_weight_at_eos_index(cfg):
    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    assert criterion.loss.empty_weight[-1].item() == pytest.approx(cfg.loss.eos_coef)
    assert criterion.loss.empty_weight.shape[0] == NUM_CLASSES + 1


def test_num_points_from_cfg(cfg):
    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    assert criterion.loss.num_points == 12544
    assert criterion.loss.num_points == cfg.loss.num_points
    assert criterion.loss.oversample_ratio == cfg.loss.oversample_ratio
    assert criterion.loss.importance_sample_ratio == cfg.loss.importance_sample_ratio


def test_total_equals_weighted_sum_of_raw_parts(cfg):
    """`total` equals sum(weight * raw) over every prediction set, rebuilt independently from a direct Mask2FormerLoss call."""

    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    num_sets = cfg.head.decoder_layers + 1
    outputs = _fake_outputs(num_sets)
    mask_labels, class_labels = _labels_with_instances([3, 0])

    # Matcher (Hungarian) und Point-Sampling ziehen ueber torch.rand -- ein zweiter
    # Aufruf mit denselben Eingaben ist NICHT deterministisch gleich, es sei denn der
    # Zufallszustand wird vor JEDEM der beiden Aufrufe identisch zurueckgesetzt.
    torch.manual_seed(0)
    total, parts = criterion(outputs, mask_labels, class_labels)

    assert len(parts) == 3 * num_sets

    main_class = outputs["class_logits"][-1]
    main_mask = outputs["mask_logits"][-1]
    aux = [
        {"masks_queries_logits": mm, "class_queries_logits": cc}
        for mm, cc in zip(outputs["mask_logits"][:-1], outputs["class_logits"][:-1])
    ]
    torch.manual_seed(0)
    raw = criterion.loss(
        masks_queries_logits=main_mask,
        class_queries_logits=main_class,
        mask_labels=mask_labels,
        class_labels=class_labels,
        auxiliary_predictions=aux,
    )

    weight_of = {
        "loss_cross_entropy": cfg.loss.class_weight,
        "loss_mask": cfg.loss.mask_weight,
        "loss_dice": cfg.loss.dice_weight,
    }
    reconstructed_total = 0.0
    for key, raw_value in raw.items():
        weight = next(w for base, w in weight_of.items() if base in key)
        reconstructed_total += weight * float(raw_value.detach())
        assert parts[key] == pytest.approx(weight * float(raw_value.detach()), rel=1e-4)

    assert float(total.detach()) == pytest.approx(reconstructed_total, rel=1e-4)


def test_deep_supervision_invariant_part_count_matches_decoder_layers(cfg):
    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    num_sets = cfg.head.decoder_layers + 1
    outputs = _fake_outputs(num_sets)
    mask_labels, class_labels = _labels_with_instances([1, 2])

    _, parts = criterion(outputs, mask_labels, class_labels)
    assert len(parts) == 3 * (cfg.head.decoder_layers + 1)


def test_empty_image_yields_finite_grad_carrying_loss(cfg):
    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    outputs = _fake_outputs(cfg.head.decoder_layers + 1)
    # Ein Bild ohne jede Instanz -- Tensor der Form (0, H, W), KEINE leere Python-Liste.
    mask_labels, class_labels = _labels_with_instances([0, 0])

    total, parts = criterion(outputs, mask_labels, class_labels)

    assert torch.isfinite(total)
    assert total.requires_grad
    for value in parts.values():
        assert value == value  # nicht NaN (NaN != NaN)


def test_deep_supervision_false_drops_auxiliary_terms(cfg):
    """With head.deep_supervision=False the auxiliary terms vanish and only the last set's three terms remain."""

    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, deep_supervision=False)
    outputs = _fake_outputs(cfg.head.decoder_layers + 1)
    mask_labels, class_labels = _labels_with_instances([1, 2])

    _, parts = criterion(outputs, mask_labels, class_labels)
    assert len(parts) == 3
    assert set(parts) == {"loss_cross_entropy", "loss_mask", "loss_dice"}


def test_matcher_draws_uniform_points(monkeypatch, cfg):
    """Replaces `torch.rand` globally with a counting wrapper that delegates to the real function."""

    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    calls = []
    original_rand = torch.rand

    def _counting_rand(*args, **kwargs):
        calls.append(args)
        return original_rand(*args, **kwargs)

    monkeypatch.setattr(torch, "rand", _counting_rand)

    outputs = _fake_outputs(cfg.head.decoder_layers + 1)
    mask_labels, class_labels = _labels_with_instances([2, 1])
    criterion(outputs, mask_labels, class_labels)

    matcher_calls = [c for c in calls if len(c) >= 3 and c[0] == 1 and c[2] == 2]
    assert matcher_calls, "kein torch.rand(1, num_points, 2, ...)-Aufruf beobachtet"
    assert matcher_calls[0][1] == cfg.loss.num_points


def test_criterion_calls_sample_points_using_uncertainty_with_cfg_ratios(monkeypatch, cfg):
    criterion = BaselineCriterion(cfg.loss, NUM_CLASSES, cfg.head.deep_supervision)
    captured = {}
    original = m2f.Mask2FormerLoss.sample_points_using_uncertainty

    def _capturing(self, logits, uncertainty_function, num_points, oversample_ratio, importance_sample_ratio):
        captured["args"] = (num_points, oversample_ratio, importance_sample_ratio)
        return original(self, logits, uncertainty_function, num_points, oversample_ratio, importance_sample_ratio)

    monkeypatch.setattr(m2f.Mask2FormerLoss, "sample_points_using_uncertainty", _capturing)

    outputs = _fake_outputs(cfg.head.decoder_layers + 1)
    mask_labels, class_labels = _labels_with_instances([1, 1])
    criterion(outputs, mask_labels, class_labels)

    assert captured["args"] == (
        cfg.loss.num_points,
        cfg.loss.oversample_ratio,
        cfg.loss.importance_sample_ratio,
    )
    assert captured["args"] == (12544, 3.0, 0.75)
