"""Baseline model: backbone wrapper (`encoder`), mask feature builder and query decoder.

The backbone wrapper is stored as `self.encoder`, not `self.backbone`: `build_param_groups` assigns the
backbone LR multiplier by the substring "backbone" in the full parameter name, so `encoder.backbone.*`
is scaled while `encoder.tap_proj.*` / `encoder.tap_norms.*` keep the full learning rate.
"""

from __future__ import annotations

import torch
from torch import nn

from frozen_backbones.models.head import BaselineQueryDecoder, MaskFeatureBuilder


class BaselineModel(nn.Module):
    def __init__(self, backbone: nn.Module, head_cfg, loss_cfg) -> None:
        # loss_cfg is required (no default): an optional default would let the HF config fields silently fall back.
        super().__init__()
        self.encoder = backbone  # deliberately not "self.backbone", see module docstring
        self.mask_feature_builder = MaskFeatureBuilder(
            head_cfg.d_model, head_cfg.mask_dim, mask_fusion=head_cfg.mask_fusion
        )
        self.decoder = BaselineQueryDecoder(head_cfg, loss_cfg)

    def forward(self, images_uint8: torch.Tensor) -> dict[str, list[torch.Tensor]]:
        taps = self.encoder(images_uint8)
        mask_features = self.mask_feature_builder(taps)
        return self.decoder(taps, mask_features)

    @torch.no_grad()
    def predict(self, images_uint8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Last decoder layer's class and mask logits for post-processing (deep supervision is irrelevant at inference)."""
        outputs = self.forward(images_uint8)
        return outputs["class_logits"][-1], outputs["mask_logits"][-1]

    def count_parameters(self) -> dict[str, int]:
        """Parameter count per top-level group (diagnostic; the real LR/wd split is in the param-group manifest)."""
        counts: dict[str, int] = {}
        for name, param in self.named_parameters():
            top = name.split(".", 1)[0]
            counts[top] = counts.get(top, 0) + param.numel()
        return counts
