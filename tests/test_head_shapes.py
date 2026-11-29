"""Head output shapes, attention-mask release, hf_cfg field check."""

from __future__ import annotations

import pytest


torch = pytest.importorskip("torch")

from frozen_backbones.models.head import (  # noqa: E402
    BaselineQueryDecoder,
    MaskFeatureBuilder,
    _release_fully_masked_rows,
)
from frozen_backbones.tests_support import load_full_cfg, make_dummy_backbone  # noqa: E402


BATCH = 2


@pytest.fixture(scope="module")
def cfg():
    return load_full_cfg()


@pytest.fixture()
def taps(cfg):
    backbone = make_dummy_backbone(d_model=cfg.head.d_model)
    images = torch.randint(0, 256, (BATCH, 3, 288, 512), dtype=torch.uint8)
    return backbone(images)


def test_mask_feature_builder_shape(cfg, taps):
    builder = MaskFeatureBuilder(cfg.head.d_model, cfg.head.mask_dim, mask_fusion=cfg.head.mask_fusion)
    out = builder(taps)
    assert out.shape == (BATCH, cfg.head.mask_dim, 36, 64)


def test_mask_feature_builder_rejects_indivisible_mask_dim():
    with pytest.raises(ValueError):
        MaskFeatureBuilder(d_model=256, mask_dim=250, mask_fusion='sum_conv3x3', num_groups=32)


def test_decoder_output_shapes(cfg, taps):
    decoder = BaselineQueryDecoder(cfg.head, cfg.loss)
    mask_features = MaskFeatureBuilder(cfg.head.d_model, cfg.head.mask_dim, mask_fusion=cfg.head.mask_fusion)(taps)

    outputs = decoder(taps, mask_features)

    expected_sets = cfg.head.decoder_layers + 1
    assert len(outputs["class_logits"]) == expected_sets
    assert len(outputs["mask_logits"]) == expected_sets

    for class_logits in outputs["class_logits"]:
        assert class_logits.shape == (BATCH, cfg.head.num_queries, cfg.head.num_classes + 1)
    for mask_logits in outputs["mask_logits"]:
        assert mask_logits.shape == (BATCH, cfg.head.num_queries, 36, 64)


def test_decoder_output_is_differentiable(cfg, taps):
    decoder = BaselineQueryDecoder(cfg.head, cfg.loss)
    mask_features = MaskFeatureBuilder(cfg.head.d_model, cfg.head.mask_dim, mask_fusion=cfg.head.mask_fusion)(taps)
    # Taps muessen selbst grad-faehig sein, um die Differenzierbarkeit durch den Decoder
    # zu pruefen (make_dummy_backbone() liefert das ueber seine eigenen Parameter bereits).
    outputs = decoder(taps, mask_features)
    loss = sum(m.sum() + c.sum() for m, c in zip(outputs["mask_logits"], outputs["class_logits"]))
    loss.backward()
    assert decoder.class_embed.weight.grad is not None
    assert decoder.mask_predictor.mask_embedder.layers[0].layers[0].weight.grad is not None


def test_hf_cfg_fields_are_explicitly_cfg_derived(cfg):
    decoder = BaselineQueryDecoder(cfg.head, cfg.loss)
    hf_cfg = decoder.hf_cfg

    assert hf_cfg.hidden_dim == cfg.head.d_model
    assert hf_cfg.dim_feedforward == cfg.head.ffn_dim
    assert hf_cfg.num_attention_heads == cfg.head.num_heads
    assert hf_cfg.decoder_layers == cfg.head.decoder_layers + 1
    assert hf_cfg.num_queries == cfg.head.num_queries
    assert hf_cfg.mask_feature_size == cfg.head.mask_dim
    assert hf_cfg.feature_size == cfg.head.d_model
    assert hf_cfg.num_labels == cfg.head.num_classes

    assert hf_cfg.no_object_weight == cfg.loss.eos_coef
    assert hf_cfg.class_weight == cfg.loss.class_weight
    assert hf_cfg.mask_weight == cfg.loss.mask_weight
    assert hf_cfg.dice_weight == cfg.loss.dice_weight
    assert hf_cfg.train_num_points == cfg.loss.num_points
    assert hf_cfg.oversample_ratio == cfg.loss.oversample_ratio
    assert hf_cfg.importance_sample_ratio == cfg.loss.importance_sample_ratio

    assert hf_cfg.pre_norm is False
    assert hf_cfg.enforce_input_projection is False
    assert hf_cfg.activation_function == "relu"
    assert hf_cfg.dropout == 0.0


def test_pos_feats_mismatch_raises(cfg):
    from omegaconf import OmegaConf

    bad_head = OmegaConf.merge(cfg.head, {"pos_feats": 100})  # 2*100 != d_model(256)
    with pytest.raises(ValueError):
        BaselineQueryDecoder(bad_head, cfg.loss)


def test_release_fully_masked_rows_unmasks_saturated_row_only():
    # [batch*heads=1, queries=3, source=4]; Zeile 1 ist vollstaendig maskiert (alle True).
    attention_mask = torch.tensor(
        [
            [
                [False, True, False, False],
                [True, True, True, True],
                [True, True, False, True],
            ]
        ]
    )
    released = _release_fully_masked_rows(attention_mask)

    assert torch.equal(released[0, 0], attention_mask[0, 0]), "unbetroffene Zeile bleibt gleich"
    assert not released[0, 1].any(), "vollstaendig maskierte Zeile wird komplett freigegeben"
    assert torch.equal(released[0, 2], attention_mask[0, 2]), "teilmaskierte Zeile bleibt gleich"


def test_release_fully_masked_rows_noop_when_nothing_saturated():
    attention_mask = torch.tensor([[[False, True], [True, False]]])
    released = _release_fully_masked_rows(attention_mask)
    assert torch.equal(released, attention_mask)
