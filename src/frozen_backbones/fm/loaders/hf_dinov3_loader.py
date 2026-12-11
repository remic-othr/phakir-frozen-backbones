"""Loader for the generic DINOv3 family (S/16, B/16, L/16) from HF-transformers safetensors.

transformers 5.17 has no Dinov3Model, so the keys are mapped by hand onto timm's Eva (`qkv_fused=False`, k_proj has no
bias; verified key by key). `embeddings.mask_token` is dropped; `layer.N.attention.o_proj` -> `blocks.N.attn.proj`;
`layer_scale{1,2}.lambda1` -> `gamma_{1,2}`. MLP: up/down_proj -> fc1/fc2. No pos_embed (RoPE only).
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

_TIMM_ARCH_KWARGS = dict(
    pretrained=False,
    num_classes=0,
    qkv_fused=False,
    qkv_bias=True,
    dynamic_img_size=True,
)


def _convert_hf_dinov3(raw: dict, context: str) -> dict:
    """Map HF-transformers key names to timm Eva key names (see module docstring)."""
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if k == "embeddings.mask_token":
            continue  # pretraining artifact, not an encoder parameter
        if k == "embeddings.cls_token":
            out["cls_token"] = v
            continue
        if k == "embeddings.register_tokens":
            out["reg_token"] = v
            continue
        if k == "embeddings.patch_embeddings.weight":
            out["patch_embed.proj.weight"] = v
            continue
        if k == "embeddings.patch_embeddings.bias":
            out["patch_embed.proj.bias"] = v
            continue
        if k in ("norm.weight", "norm.bias"):
            out[k] = v
            continue
        if not k.startswith("layer."):
            raise KeyError(f"[{context}] hf_dinov3_loader: unknown top-level key {k!r}.")

        parts = k.split(".")
        n = parts[1]
        rest = ".".join(parts[2:])
        prefix = f"blocks.{n}."
        if rest in ("attention.q_proj.weight", "attention.q_proj.bias"):
            out[prefix + "attn." + rest[len("attention."):]] = v
        elif rest == "attention.k_proj.weight":
            out[prefix + "attn.k_proj.weight"] = v
        elif rest in ("attention.v_proj.weight", "attention.v_proj.bias"):
            out[prefix + "attn." + rest[len("attention."):]] = v
        elif rest == "attention.o_proj.weight":
            out[prefix + "attn.proj.weight"] = v
        elif rest == "attention.o_proj.bias":
            out[prefix + "attn.proj.bias"] = v
        elif rest == "layer_scale1.lambda1":
            out[prefix + "gamma_1"] = v
        elif rest == "layer_scale2.lambda1":
            out[prefix + "gamma_2"] = v
        elif rest in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
            out[prefix + rest] = v
        elif rest == "mlp.up_proj.weight":
            out[prefix + "mlp.fc1.weight"] = v
        elif rest == "mlp.up_proj.bias":
            out[prefix + "mlp.fc1.bias"] = v
        elif rest == "mlp.down_proj.weight":
            out[prefix + "mlp.fc2.weight"] = v
        elif rest == "mlp.down_proj.bias":
            out[prefix + "mlp.fc2.bias"] = v
        else:
            raise KeyError(f"[{context}] hf_dinov3_loader: unknown layer key remainder "
                            f"{rest!r} (full key {k!r}).")
    return out


def build_hf_dinov3_backbone(
    spec: BackboneSpec,
    input_hw: tuple[int, int],
    weights_path: str | Path,
) -> torch.nn.Module:
    model = timm.create_model(spec.timm_arch, **_TIMM_ARCH_KWARGS)

    raw = _load_raw_checkpoint(Path(weights_path))
    filtered = _convert_hf_dinov3(raw, context=spec.key)

    excused = _strict_load_with_exceptions(model, filtered, allowed_missing=[], context=spec.key)
    assert not excused
    return model
