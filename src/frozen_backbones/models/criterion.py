"""Mask2Former loss for the baseline, built on the HF `Mask2FormerLoss` (transformers 5.17).

- Matching points are drawn uniformly (one set per image for prediction and GT); masks are sampled with
  `grid_sample` on normalized coordinates, so `mask_labels` must be passed at full training resolution.
- HF `Mask2FormerLoss.forward` returns unweighted losses; the weighting (substring match on `weight_dict`)
  is reproduced in `forward()` out-of-place. Images without instances are `(0, H, W)` tensors.
- The effective no-object weight in the total loss is `class_weight * no_object_weight`.

The loss, its Hungarian matcher and the reproduced weighting loop come from Hugging Face transformers (Apache-2.0),
whose Mask2Former is a port of facebookresearch/Mask2Former (MIT; Cheng et al., CVPR 2022).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from transformers.models.mask2former.modeling_mask2former import Mask2FormerLoss

from frozen_backbones.models.head import build_hf_cfg


class BaselineCriterion(nn.Module):
    def __init__(self, cfg_loss, num_classes: int, deep_supervision: bool) -> None:
        # deep_supervision is required: when False the auxiliary prediction sets get no loss term (they are
        # still computed, being part of the masked cross-attention chain).
        super().__init__()
        self.deep_supervision = deep_supervision

        matcher_cfg = cfg_loss.matcher
        # HF builds its matcher from class/mask/dice weights, so loss.matcher.* must equal the loss weights.
        if not math.isclose(matcher_cfg.cost_class, cfg_loss.class_weight):
            raise ValueError("loss.matcher.cost_class must equal loss.class_weight.")
        if not math.isclose(matcher_cfg.cost_mask, cfg_loss.mask_weight):
            raise ValueError("loss.matcher.cost_mask must equal loss.mask_weight.")
        if not math.isclose(matcher_cfg.cost_dice, cfg_loss.dice_weight):
            raise ValueError("loss.matcher.cost_dice must equal loss.dice_weight.")

        self.hf_cfg = build_hf_cfg(num_classes, cfg_head=None, cfg_loss=cfg_loss)

        self.weight_dict = {
            "loss_cross_entropy": cfg_loss.class_weight,
            "loss_mask": cfg_loss.mask_weight,
            "loss_dice": cfg_loss.dice_weight,
        }
        self.loss = Mask2FormerLoss(config=self.hf_cfg, weight_dict=self.weight_dict)
        # Alias of the matcher HF builds inside Mask2FormerLoss (stateless, no parameters).
        self.matcher = self.loss.matcher

    def forward(
        self,
        outputs: dict[str, list[torch.Tensor]],
        mask_labels: list[torch.Tensor],
        class_labels: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        class_logits_sets = outputs["class_logits"]
        mask_logits_sets = outputs["mask_logits"]
        if len(class_logits_sets) != len(mask_logits_sets):
            raise ValueError("class_logits and mask_logits must have the same number of sets.")

        main_class = class_logits_sets[-1]
        main_mask = mask_logits_sets[-1]
        auxiliary_predictions = (
            [
                {"masks_queries_logits": m, "class_queries_logits": c}
                for m, c in zip(mask_logits_sets[:-1], class_logits_sets[:-1])
            ]
            if self.deep_supervision
            else None
        )

        # The dataset yields bool masks [N,h,w]; sample_point/grid_sample need float.
        mask_labels = [
            m.float() if m.dtype == torch.bool else m for m in mask_labels
        ]

        raw_loss_dict = self.loss(
            masks_queries_logits=main_mask,
            class_queries_logits=main_class,
            mask_labels=mask_labels,
            class_labels=class_labels,
            auxiliary_predictions=auxiliary_predictions,
        )

        # As in Mask2FormerForUniversalSegmentation.get_loss_dict: substring match, so "loss_mask_3" inherits
        # the factor of "loss_mask".
        weighted: dict[str, torch.Tensor] = dict(raw_loss_dict)
        for key, weight in self.weight_dict.items():
            for loss_key in list(weighted.keys()):
                if key in loss_key:
                    weighted[loss_key] = weighted[loss_key] * weight

        total = sum(weighted.values())
        parts = {k: float(v.detach().cpu()) for k, v in weighted.items()}
        return total, parts
