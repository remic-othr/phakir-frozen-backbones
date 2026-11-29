"""Pinned HF API surface, version and internals.

The verified source locations are kept as runnable assertions, so a transformers upgrade fails here before it silently affects head.py or criterion.py.
"""

from __future__ import annotations

import inspect

import pytest


transformers = pytest.importorskip("transformers")

from transformers.models.mask2former.configuration_mask2former import (  # noqa: E402
    Mask2FormerConfig,
)
from transformers.models.mask2former.modeling_mask2former import (  # noqa: E402
    Mask2FormerHungarianMatcher,
    Mask2FormerLoss,
    Mask2FormerMaskedAttentionDecoder,
    Mask2FormerMaskedAttentionDecoderLayer,
    Mask2FormerMaskPredictor,
    Mask2FormerSinePositionEmbedding,
    sample_point,
)


def test_pinned_version():
    assert transformers.__version__ == "5.17.0", (
        "Diese Testsuite und head.py/criterion.py sind gegen 5.17.0 verifiziert — eine "
        "andere Version braucht eine neue Runde am Primärquellen-Code."
    )


def test_import_paths_exist():
    import transformers.models.mask2former.modeling_mask2former as m

    assert m.__file__.endswith("modeling_mask2former.py")
    for cls_name in (
        "Mask2FormerConfig",
        "Mask2FormerLoss",
        "Mask2FormerHungarianMatcher",
        "Mask2FormerMaskedAttentionDecoderLayer",
        "Mask2FormerMaskPredictor",
        "Mask2FormerSinePositionEmbedding",
    ):
        assert hasattr(m, cls_name) or cls_name == "Mask2FormerConfig"


def test_num_feature_levels_hardcoded_at_3_not_from_config():
    """The HF decoder cannot be switched to four levels: Mask2FormerConfig has no `num_feature_levels` field and the decoder source assigns the literal 3."""

    cfg = Mask2FormerConfig()
    assert not hasattr(cfg, "num_feature_levels")

    source = inspect.getsource(Mask2FormerMaskedAttentionDecoder.__init__)
    assert "self.num_feature_levels = 3" in source
    assert "config.num_feature_levels" not in source


def test_decoder_layer_ctor_reads_only_documented_config_fields():
    """The decoder layer constructor reads exactly these config fields, so reusing the layer class in our four-level loop is safe."""

    source = inspect.getsource(Mask2FormerMaskedAttentionDecoderLayer.__init__)
    for field in (
        "config.hidden_dim",
        "config.pre_norm",
        "config.num_attention_heads",
        "config.dropout",
        "config.dim_feedforward",
    ):
        assert field in source
    for forbidden in ("config.num_feature_levels", "config.decoder_layers", "config.mask_feature_size"):
        assert forbidden not in source


def test_matcher_samples_uniform_via_torch_rand():
    source = inspect.getsource(Mask2FormerHungarianMatcher.forward)
    assert "torch.rand(1, self.num_points, 2" in source
    assert "sample_point(" in source


def test_matcher_costs_from_class_mask_dice_weight():
    source = inspect.getsource(Mask2FormerLoss.__init__)
    assert "cost_class=config.class_weight" in source
    assert "cost_dice=config.dice_weight" in source
    assert "cost_mask=config.mask_weight" in source


def test_criterion_uses_importance_sampling_not_uniform():
    source = inspect.getsource(Mask2FormerLoss.loss_masks)
    assert "sample_points_using_uncertainty" in source
    # Matcher-Quelle enthaelt genau EINEN Aufruf von torch.rand (die uniforme Ziehung);
    # loss_masks selbst ruft torch.rand nicht direkt auf, sondern delegiert an
    # sample_points_using_uncertainty (das intern torch.rand fuer den Oversample-Pool zieht,
    # aber danach ueber Unsicherheit filtert statt uniform zu bleiben).
    assert "torch.rand(1, self.num_points" not in source


def test_sample_points_using_uncertainty_signature_and_ratios():
    sig = inspect.signature(Mask2FormerLoss.sample_points_using_uncertainty)
    params = list(sig.parameters)
    assert params == [
        "self",
        "logits",
        "uncertainty_function",
        "num_points",
        "oversample_ratio",
        "importance_sample_ratio",
    ]


def test_loss_forward_does_not_apply_weight_dict():
    """`Mask2FormerLoss.forward` returns unweighted terms; weighting happens in the caller, as BaselineCriterion replicates."""

    source = inspect.getsource(Mask2FormerLoss.forward)
    assert "self.weight_dict" not in source


def test_mask_predictor_returns_mask_and_attention_mask_with_correct_polarity():
    source = inspect.getsource(Mask2FormerMaskPredictor.forward)
    assert "< 0.5).bool()" in source
    assert "outputs_mask, attention_mask" in source


def test_fully_masked_row_release_lives_in_decoder_loop_not_mask_predictor():
    decoder_source = inspect.getsource(Mask2FormerMaskedAttentionDecoder.forward)
    assert "attention_mask.sum(-1) != attention_mask.shape[-1]" in decoder_source
    predictor_source = inspect.getsource(Mask2FormerMaskPredictor.forward)
    assert "sum(-1)" not in predictor_source


def test_sine_position_embedding_channel_count():
    pe = Mask2FormerSinePositionEmbedding(num_position_features=128, normalize=True)
    import torch

    shape = torch.Size([2, 256, 4, 5])
    out = pe(shape, torch.device("cpu"), torch.float32, None)
    assert out.shape == (2, 256, 4, 5)  # 2 * num_position_features == d_model


def test_num_labels_derived_from_id2label_not_a_direct_kwarg():
    cfg = Mask2FormerConfig(id2label={i: str(i) for i in range(19)})
    assert cfg.num_labels == 19
    assert "num_labels" not in inspect.signature(Mask2FormerConfig.__init__).parameters


def test_decoder_layers_plus_one_convention():
    """The HF decoder uses `config.decoder_layers - 1` real layers, so hf_cfg.decoder_layers = cfg_head.decoder_layers + 1 == 7."""

    source = inspect.getsource(Mask2FormerMaskedAttentionDecoder.__init__)
    assert "self.decoder_layers = config.decoder_layers - 1" in source


def test_sample_point_uses_grid_sample_no_resize():
    """`sample_point` normalises coordinates and calls grid_sample, so prediction and target masks may have different (H, W)."""

    source = inspect.getsource(sample_point)
    assert "grid_sample" in source
    assert "interpolate" not in source
