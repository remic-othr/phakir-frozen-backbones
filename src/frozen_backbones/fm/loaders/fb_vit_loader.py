"""Loader for fb-native DINOv3-SurgeNetXL checkpoints (S/16, B/16, L/16) that timm's filter does not handle.

These checkpoints carry one fused `qkv.bias` (no q_bias/v_bias split, no storage_tokens). The conversion applies the
split convention of timm's `eva.checkpoint_filter_fn` for DINOv3 without its gate and keeps the K part of the bias.
DINOv2 SurgeNetXL checkpoints load strictly through `timm_loader`; the generic DINOv3 family lives in `hf_dinov3_loader`.
"""

from __future__ import annotations

import logging
from pathlib import Path

import timm
import torch

from frozen_backbones.fm.loaders.timm_loader import (
    _load_raw_checkpoint,
    _strict_load_with_exceptions,
)
from frozen_backbones.fm.registry import BackboneSpec


logger = logging.getLogger(__name__)


def _convert_dinov3_fused_qkv(raw: dict, model: torch.nn.Module) -> tuple[dict, dict]:
    """Convert an fb-native DINOv3 checkpoint (fused qkv.bias, no register tokens) to the key names of timm's
    `Eva` with `qkv_fused=True, qkv_bias=True`.

    The K third of the fused bias is kept, not dropped: DINOv3 applies RoPE to k after the bias addition, so a K
    bias is position dependent (dropping it changed tap outputs by up to 0.88 at a mean activation of 0.25).
    `EvaAttention.k_bias` is a non-persistent buffer, so the values are returned separately and copied after the
    strict load (see `build_fb_vit_backbone`).
    """
    out = {}
    k_bias_by_block = {}
    for k, v in raw.items():
        if k == "rope_embed" or k.startswith("rope_embed."):
            continue  # non-persistent buffer, rebuilt by timm at runtime
        if k == "mask_token":
            continue  # pretraining artifact, not an encoder parameter
        if k.endswith("attn.qkv.bias"):
            q_bias_key = k.replace("qkv.bias", "q_bias")
            v_bias_key = k.replace("qkv.bias", "v_bias")
            qv, kv, vv = v.chunk(3, dim=-1)
            out[q_bias_key] = qv
            out[v_bias_key] = vv
            k_bias_by_block[k.replace(".attn.qkv.bias", "")] = kv
            continue
        out[k] = v
    return out, k_bias_by_block


_SUPPORTED_KEYS = (
    "dinov3_vits16_surgenetxl",
    "dinov3_vitb16_surgenetxl",
    "dinov3_vitl16_surgenetxl",
)


def build_fb_vit_backbone(
    spec: BackboneSpec,
    input_hw: tuple[int, int],
    weights_path: Path,
) -> torch.nn.Module:
    if spec.key not in _SUPPORTED_KEYS:
        raise KeyError(
            f"fb_vit_loader only supports {_SUPPORTED_KEYS}, not {spec.key!r}."
        )

    model = timm.create_model(
        spec.timm_arch,
        pretrained=False,
        num_classes=0,
        qkv_bias=True,       # the checkpoint carries a qkv bias
        num_reg_tokens=0,    # no storage_tokens/registers in the checkpoint
        dynamic_img_size=True,
    )

    raw = _load_raw_checkpoint(Path(weights_path))
    filtered, k_bias_by_block = _convert_dinov3_fused_qkv(raw, model)

    excused = _strict_load_with_exceptions(model, filtered, allowed_missing=[], context=spec.key)
    assert not excused

    # Copy the K bias onto the non-persistent buffer (load_state_dict cannot reach it).
    block_by_prefix = dict(model.named_modules())
    n_applied = 0
    for block_prefix, kbias in k_bias_by_block.items():
        attn_module = block_by_prefix[f"{block_prefix}.attn"]
        assert attn_module.k_bias.shape == kbias.shape, (
            f"[{spec.key}] k_bias shape mismatch at {block_prefix}: "
            f"checkpoint {tuple(kbias.shape)}, model {tuple(attn_module.k_bias.shape)}."
        )
        attn_module.k_bias.data.copy_(kbias)
        n_applied += 1
    logger.info("[%s] K bias (middle third of the fused qkv.bias) copied onto %d blocks.", spec.key, n_applied)
    return model
