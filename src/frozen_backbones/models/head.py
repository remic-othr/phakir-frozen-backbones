"""Mask2Former-style query decoder head over four equally sized tap levels (36x64 grid).

Own thin decoder loop reusing HF layer, mask predictor and sine position embedding, because the HF decoder
hard-codes three feature levels. Memory per level is `tap.flatten(2) + level_embed[i]` as `[HW, B, C]`.
The mask predictor returns a bool attention mask (True = blocked); rows masked everywhere are released before
each layer. `class_logits`/`mask_logits` have length `decoder_layers + 1`; `hf_cfg.decoder_layers = decoder_layers + 1`
is intentional (HF counts the extra loss layer).

The reused modules and the one reproduced snippet (`_release_fully_masked_rows`) come from Hugging Face transformers
(Apache-2.0), whose Mask2Former is a port of facebookresearch/Mask2Former (MIT; Cheng et al., CVPR 2022).
"""

from __future__ import annotations

import torch
from torch import nn
from transformers.models.mask2former.configuration_mask2former import Mask2FormerConfig
from transformers.models.mask2former.modeling_mask2former import (
    Mask2FormerMaskedAttentionDecoderLayer,
    Mask2FormerMaskPredictor,
    Mask2FormerSinePositionEmbedding,
)


class MaskFeatureBuilder(nn.Module):
    """mask_features = GroupNorm(32)(Conv3x3(sum(taps))); taps arrive layer-normed and projected to `d_model`."""

    def __init__(self, d_model: int, mask_dim: int, mask_fusion: str, num_groups: int = 32) -> None:
        super().__init__()
        if mask_fusion != "sum_conv3x3":
            # head.mask_fusion is an enum with one implemented variant; reject anything else instead of ignoring it.
            raise NotImplementedError(
                f"head.mask_fusion={mask_fusion!r} is not implemented; only "
                "'sum_conv3x3' (GroupNorm(Conv3x3(sum(taps))))."
            )
        if mask_dim % num_groups != 0:
            raise ValueError(
                f"mask_dim ({mask_dim}) must be divisible by num_groups ({num_groups}) (GroupNorm requirement)."
            )
        self.conv = nn.Conv2d(d_model, mask_dim, kernel_size=3, padding=1)
        self.norm = nn.GroupNorm(num_groups=num_groups, num_channels=mask_dim)

    def forward(self, taps: list[torch.Tensor]) -> torch.Tensor:
        fused = torch.stack(list(taps), dim=0).sum(dim=0)
        return self.norm(self.conv(fused))


def build_hf_cfg(num_classes: int, cfg_head=None, cfg_loss=None) -> Mask2FormerConfig:
    """Build a `Mask2FormerConfig` purely from our config so no field silently keeps an HF default.

    `cfg_head` and `cfg_loss` are independently optional (decoder and criterion each know only their part).
    Several HF defaults (no_object_weight, class/mask/dice weights, train_num_points, oversample/importance
    ratios) equal our values numerically, so a missing assignment would only surface when an ablation changes one.
    """

    kwargs: dict = {"id2label": {i: str(i) for i in range(num_classes)}}

    if cfg_head is not None:
        kwargs.update(
            hidden_dim=cfg_head.d_model,
            dim_feedforward=cfg_head.ffn_dim,
            num_attention_heads=cfg_head.num_heads,
            decoder_layers=cfg_head.decoder_layers + 1,
            num_queries=cfg_head.num_queries,
            mask_feature_size=cfg_head.mask_dim,
            feature_size=cfg_head.d_model,
            pre_norm=False,
            enforce_input_projection=False,
            activation_function="relu",
            dropout=0.0,
        )

    if cfg_loss is not None:
        kwargs.update(
            no_object_weight=cfg_loss.eos_coef,
            class_weight=cfg_loss.class_weight,
            mask_weight=cfg_loss.mask_weight,
            dice_weight=cfg_loss.dice_weight,
            train_num_points=cfg_loss.num_points,
            oversample_ratio=cfg_loss.oversample_ratio,
            importance_sample_ratio=cfg_loss.importance_sample_ratio,
        )

    return Mask2FormerConfig(**kwargs)


def _release_fully_masked_rows(attention_mask: torch.Tensor) -> torch.Tensor:
    """Release query rows masked on every memory position (the same two lines as HF's decoder forward)."""

    where = (attention_mask.sum(-1) != attention_mask.shape[-1]).to(attention_mask.dtype)
    return attention_mask * where.unsqueeze(-1)


class BaselineQueryDecoder(nn.Module):
    """Thin decoder loop over four equally sized 36x64 levels, reusing HF layer, mask predictor and sine PE
    (the HF decoder modules hard-code three levels)."""

    def __init__(self, cfg_head, cfg_loss) -> None:
        # cfg_loss is required (no default): a forgotten one would leave HF defaults that currently equal our values.
        super().__init__()

        d_model = cfg_head.d_model
        pos_feats = cfg_head.pos_feats
        if 2 * pos_feats != d_model:
            raise ValueError(
                f"head.pos_feats ({pos_feats}) must be d_model/2 ({d_model / 2}); "
                "Mask2FormerSinePositionEmbedding yields 2*num_position_features channels."
            )

        self.num_levels = cfg_head.num_levels
        self.num_layers = cfg_head.decoder_layers  # actual layer count
        self.num_queries = cfg_head.num_queries

        self.hf_cfg = build_hf_cfg(cfg_head.num_classes, cfg_head=cfg_head, cfg_loss=cfg_loss)

        # Content and position queries are separate; the position embedding is added in cross- and self-attention.
        self.queries_features = nn.Embedding(self.num_queries, d_model)
        self.queries_embedder = nn.Embedding(self.num_queries, d_model)
        self.level_embed = nn.Embedding(self.num_levels, d_model)
        self.position_embedder = Mask2FormerSinePositionEmbedding(
            num_position_features=pos_feats, normalize=True
        )

        self.layers = nn.ModuleList(
            [Mask2FormerMaskedAttentionDecoderLayer(self.hf_cfg) for _ in range(self.num_layers)]
        )
        self.decoder_norm = nn.LayerNorm(d_model)
        self.mask_predictor = Mask2FormerMaskPredictor(
            hidden_size=d_model,
            num_heads=cfg_head.num_heads,
            mask_feature_size=cfg_head.mask_dim,
        )
        self.class_embed = nn.Linear(d_model, cfg_head.num_classes + 1)

    def forward(
        self, taps: list[torch.Tensor], mask_features: torch.Tensor
    ) -> dict[str, list[torch.Tensor]]:
        if len(taps) != self.num_levels:
            raise ValueError(f"Expected {self.num_levels} taps, got {len(taps)}.")

        batch_size = taps[0].shape[0]
        grid_hw = taps[0].shape[-2:]  # identical for all four levels (36, 64)

        memory: list[torch.Tensor] = []
        position_embeddings: list[torch.Tensor] = []
        for level_idx, tap in enumerate(taps):
            pe = self.position_embedder(tap.shape, tap.device, tap.dtype, None)
            position_embeddings.append(pe.flatten(2).permute(2, 0, 1))  # [HW, B, d_model]

            level_vec = self.level_embed.weight[level_idx][None, :, None]
            mem = tap.flatten(2) + level_vec  # [B, d_model, HW]
            memory.append(mem.permute(2, 0, 1))  # [HW, B, d_model]

        query_content = self.queries_features.weight.unsqueeze(1).repeat(1, batch_size, 1)
        query_position = self.queries_embedder.weight.unsqueeze(1).repeat(1, batch_size, 1)

        hidden_states = query_content
        intermediate_hidden = [self.decoder_norm(hidden_states)]

        predicted_mask, attention_mask = self.mask_predictor(
            intermediate_hidden[-1], mask_features, grid_hw
        )
        mask_logits_list = [predicted_mask]

        for idx, layer in enumerate(self.layers):
            level_index = idx % self.num_levels

            attention_mask = _release_fully_masked_rows(attention_mask)

            layer_outputs = layer(
                hidden_states,
                level_index,
                None,  # attention_mask (positional, unused by HF)
                position_embeddings,
                query_position,
                memory,  # encoder_hidden_states (positional, as in HF)
                encoder_attention_mask=attention_mask,
                output_attentions=False,
            )
            hidden_states = layer_outputs[0]
            normed = self.decoder_norm(hidden_states)
            intermediate_hidden.append(normed)

            predicted_mask, attention_mask = self.mask_predictor(normed, mask_features, grid_hw)
            mask_logits_list.append(predicted_mask)

        class_logits_list = [self.class_embed(h.transpose(0, 1)) for h in intermediate_hidden]

        return {"class_logits": class_logits_list, "mask_logits": mask_logits_list}
