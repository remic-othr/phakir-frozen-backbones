"""Test infrastructure (not production code).

Loads `cfg.head`/`cfg.loss`/`cfg.optim` for tests of `models/` and `train/` via `load_config` (persist=False) and
falls back to a minimal OmegaConf with the values of `conf/defaults.yaml` if the loader is not importable.
"""

from __future__ import annotations

from omegaconf import OmegaConf


def load_full_cfg():
    try:
        from frozen_backbones.config import load_config

        cfg, _run_id, _run_dir = load_config(overlays=None, dotlist=None, persist=False)
        return cfg
    except Exception:
        return OmegaConf.create(
            {
                "head": {
                    "d_model": 256,
                    "num_queries": 100,
                    "decoder_layers": 6,
                    "ffn_dim": 2048,
                    "num_heads": 8,
                    "num_levels": 4,
                    "mask_dim": 256,
                    "num_classes": 19,
                    "deep_supervision": True,
                    "mask_fusion": "sum_conv3x3",
                    "pos_feats": 128,
                },
                "loss": {
                    "class_weight": 2.0,
                    "mask_weight": 5.0,
                    "dice_weight": 5.0,
                    "eos_coef": 0.1,
                    "num_points": 12544,
                    "oversample_ratio": 3.0,
                    "importance_sample_ratio": 0.75,
                    "matcher": {"cost_class": 2.0, "cost_mask": 5.0, "cost_dice": 5.0},
                },
                "optim": {
                    "lr": 1.0e-4,
                    "weight_decay": 0.05,
                    "wd_norm_embed": 0.0,
                    "backbone_lr_mult": 0.1,
                    "clip_grad_norm": 0.01,
                    "clip_scope": "full_model",
                    "schedule": "poly",
                    "poly_power": 0.9,
                    "warmup_images": 0,
                    "precision": "bf16",
                    "betas": [0.9, 0.999],
                },
            }
        )


def make_dummy_backbone(d_model: int = 256, grid: tuple[int, int] = (36, 64)):
    """Test double for `BaselineBackbone`: `forward(images_uint8 [B,3,H,W])` returns 4 tensors [B,d_model,36,64].

    A real `nn.Module` with the raw FM under `backbone` and `tap_proj`/`tap_norms` next to it, so
    `build_param_groups` sees the naming used inside `BaselineModel`."""

    import torch
    from torch import nn

    class _DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = nn.Conv2d(3, d_model, kernel_size=1)
            self.tap_proj = nn.ModuleList(
                [nn.Conv2d(d_model, d_model, kernel_size=1) for _ in range(4)]
            )
            self.tap_norms = nn.ModuleList([nn.GroupNorm(1, d_model) for _ in range(4)])

        def forward(self, images_uint8: torch.Tensor) -> list[torch.Tensor]:
            x = torch.nn.functional.adaptive_avg_pool2d(images_uint8.float(), grid)
            feat = self.backbone(x)
            return [self.tap_norms[i](self.tap_proj[i](feat)) for i in range(4)]

    return _DummyBackbone()
