"""Parameter groups, optimizer, poly schedule and gradient clipping.

LR rule: `"backbone" in name` on the full dotted parameter name scales the learning rate (LoRA parameters inside the
backbone included), the same substring rule the Mask2Former reference recipe applies to module names.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


_EMBEDDING_TAIL_NAMES = {"pos_embed", "cls_token", "register_tokens", "level_embed"}


def _is_norm_module(module: nn.Module) -> bool:
    # Predicate on the class name rather than a fixed type list, so e.g. HF decoder-layer LayerNorms count too.
    return "Norm" in type(module).__name__


def build_param_groups(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    wd_norm_embed: float,
    backbone_lr_mult: float,
) -> tuple[list[dict], list[dict]]:
    """`"backbone" in name` -> lr * backbone_lr_mult (also hits LoRA parameters inside the backbone).

    Norm modules, `nn.Embedding`, the embedding-like tails (`pos_embed`, `cls_token`, `register_tokens`,
    `level_embed`) and all biases get `wd_norm_embed` instead of `weight_decay`. The lr and wd axes are
    independent. Returns (`groups` for the optimizer, per-parameter `manifest`).
    """

    zero_wd_param_ids: set[int] = set()
    for module_name, module in model.named_modules():
        if _is_norm_module(module) or isinstance(module, nn.Embedding):
            for param in module.parameters(recurse=False):
                zero_wd_param_ids.add(id(param))

    buckets: dict[tuple[float, float], dict] = {}
    manifest: list[dict] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_backbone = "backbone" in name
        tail = name.rsplit(".", 1)[-1]
        is_bias = tail == "bias"
        is_embed_tail = tail in _EMBEDDING_TAIL_NAMES
        zero_wd = id(param) in zero_wd_param_ids or is_bias or is_embed_tail

        this_lr = lr * backbone_lr_mult if is_backbone else lr
        this_wd = wd_norm_embed if zero_wd else weight_decay

        key = (this_lr, this_wd)
        if key not in buckets:
            buckets[key] = {"params": [], "lr": this_lr, "weight_decay": this_wd}
        buckets[key]["params"].append(param)

        manifest.append(
            {
                "name": name,
                "lr": this_lr,
                "weight_decay": this_wd,
                "lr_group": "backbone" if is_backbone else "head",
                "zero_wd": zero_wd,
                "numel": param.numel(),
            }
        )

    return list(buckets.values()), manifest


def write_manifest(manifest: list[dict], path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def build_optimizer(groups: list[dict], cfg_optim) -> torch.optim.AdamW:
    """AdamW over prepared groups; `lr` is only a fallback because `build_param_groups` sets it per group."""
    betas = tuple(cfg_optim.betas)
    return torch.optim.AdamW(groups, lr=cfg_optim.lr, betas=betas)


class PolyLR(torch.optim.lr_scheduler.LambdaLR):
    """`lr * (1 - step/total_steps) ** power`, no warmup; one multiplier for all groups (the backbone/head split lives in the per-group lr)."""

    def __init__(self, optimizer: torch.optim.Optimizer, total_steps: int, power: float) -> None:
        self.total_steps = max(total_steps, 1)
        self.power = power

        def _factor(step: int) -> float:
            frac = min(step, self.total_steps) / self.total_steps
            return max(0.0, (1.0 - frac) ** self.power)

        super().__init__(optimizer, lr_lambda=_factor)


def build_scheduler(optimizer: torch.optim.Optimizer, cfg_optim, total_steps: int) -> PolyLR:
    """Dispatcher that reads `optim.schedule` and `optim.warmup_images`; only `poly` without warmup is implemented, anything else fails loudly."""

    if cfg_optim.schedule != "poly":
        raise NotImplementedError(
            f"optim.schedule={cfg_optim.schedule!r} is not implemented; only 'poly'."
        )
    if cfg_optim.warmup_images != 0:
        raise NotImplementedError(
            f"optim.warmup_images={cfg_optim.warmup_images!r} != 0; warmup is not implemented (no warmup is a "
            "declared deviation)."
        )
    return PolyLR(optimizer, total_steps=total_steps, power=cfg_optim.poly_power)


def clip_gradients(model: nn.Module, max_norm: float, clip_scope: str) -> torch.Tensor:
    """Gradient clipping with one global norm over ALL parameters (`full_model`, the only implemented scope)."""

    if clip_scope != "full_model":
        raise NotImplementedError(
            f"optim.clip_scope={clip_scope!r} is not implemented; only 'full_model'."
        )
    return nn.utils.clip_grad_norm_(model.parameters(), max_norm)
