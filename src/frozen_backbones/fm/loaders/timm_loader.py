"""Loader for the backbones instantiated through `timm.create_model` (all `family="vit"`).

Every case loads strictly (`load_state_dict(strict=True)`) after removing an explicitly named, logged exception list
(classification heads, DINO projection heads, MAE decoder). No case uses `strict=False` as a permanent state.
"""

from __future__ import annotations

import logging
import pickle
from collections.abc import Iterable
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file as load_safetensors

from frozen_backbones.fm.registry import BackboneSpec


logger = logging.getLogger(__name__)


class StrictLoadError(RuntimeError):
    """Missing/unexpected keys remain after removing the named exceptions."""


def _drop_prefixes(state_dict: dict, prefixes: Iterable[str]) -> tuple[dict, list]:
    dropped = [k for k in state_dict if any(k.startswith(p) for p in prefixes)]
    kept = {k: v for k, v in state_dict.items() if k not in dropped}
    return kept, dropped


def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    """Strip `prefix` from every key that has it (renamed, not dropped), e.g. 'backbone.blocks.0...' -> 'blocks.0...'."""
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def _strict_load_with_exceptions(
    model: torch.nn.Module,
    filtered: dict,
    allowed_missing: Iterable[str],
    context: str,
) -> list:
    """`load_state_dict(strict=True)` with a named, logged list of keys allowed to be missing from the checkpoint
    (they keep the timm default init). Any other deviation raises StrictLoadError.
    """
    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(filtered.keys())

    missing = model_keys - checkpoint_keys
    unexpected = checkpoint_keys - model_keys

    allowed_missing = set(allowed_missing)
    unexplained_missing = missing - allowed_missing
    if unexplained_missing or unexpected:
        raise StrictLoadError(
            f"[{context}] strict load fails after the exception list. "
            f"Unexplained missing keys ({len(unexplained_missing)}): "
            f"{sorted(unexplained_missing)[:20]}. "
            f"Unexpected keys ({len(unexpected)}): {sorted(unexpected)[:20]}."
        )

    excused = sorted(missing & allowed_missing)
    if excused:
        logger.info("[%s] allowed exception, keeping default init (%d keys): %s", context, len(excused), excused[:10])

    # Fill allowed missing keys from the current model state so the load can stay strict.
    merged = dict(model.state_dict())
    merged.update(filtered)
    result = model.load_state_dict(merged, strict=True)
    assert not result.missing_keys and not result.unexpected_keys  # by construction
    return excused


def _load_raw_checkpoint(weights_path: Path) -> dict:
    """torch.load for .pth/.bin, safetensors for .safetensors; unwraps the known wrapper keys (model/state_dict/teacher)."""
    if weights_path.suffix == ".safetensors":
        return dict(load_safetensors(str(weights_path)))

    # Some checkpoints carry an argparse.Namespace under 'args', which weights_only=True rejects. The files are
    # local (their SHA-256 is checked in fm/backbone.py), so the fallback to weights_only=False is acceptable;
    # it is limited to this error type so other load failures still surface.
    try:
        raw = torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:
        logger.warning(
            "%s: weights_only=True failed (likely an argparse.Namespace in the checkpoint); falling back to "
            "weights_only=False for this local file; its SHA-256 is checked in fm/backbone.py.", weights_path,
        )
        raw = torch.load(str(weights_path), map_location="cpu", weights_only=False)

    if isinstance(raw, dict):
        for wrap_key in ("model", "state_dict", "teacher"):
            if wrap_key in raw and isinstance(raw[wrap_key], dict):
                return dict(raw[wrap_key])
    return dict(raw)


def _build_vit_generic(
    spec: BackboneSpec,
    weights_path: Path,
    drop_prefixes: tuple[str, ...],
    allowed_missing: tuple[str, ...] = (),
    img_size: int | None = None,
) -> torch.nn.Module:
    from timm.models.vision_transformer import checkpoint_filter_fn as vit_filter

    create_kwargs = dict(pretrained=False, num_classes=0, dynamic_img_size=True)
    if img_size is not None:
        # Only set when the checkpoint was pretrained at a different resolution than the timm arch default
        # (avoids a double interpolation); dynamic_img_size resamples at every forward anyway.
        create_kwargs["img_size"] = img_size
    model = timm.create_model(spec.timm_arch, **create_kwargs)

    raw = _load_raw_checkpoint(weights_path)
    raw, dropped = _drop_prefixes(raw, drop_prefixes)
    if dropped:
        logger.info("[%s] dropped checkpoint prefixes (%d keys): %s",
                     spec.key, len(dropped), sorted(set(p.split(".")[0] for p in dropped)))
    filtered = vit_filter(raw, model)

    excused = _strict_load_with_exceptions(model, filtered, allowed_missing, context=spec.key)
    if excused:
        logger.info("[%s] strict-load exceptions: %s", spec.key, excused)
    return model


def _build_gastronet(spec: BackboneSpec, weights_path: Path) -> torch.nn.Module:
    """GastroNet-5M DINOv2 ViT-B/14+reg4: fb-native .pth with the backbone under the wrapper prefix 'backbone.';
    'dino_head.*' is dropped. The checkpoint is native at 336 px (pos_embed 577 = 24x24 + CLS), hence img_size=336.

    'mask_token' is deliberately NOT dropped here: timm's `checkpoint_filter_fn` recognizes DINOv2 only through that
    key and then converts the cls row of pos_embed itself; without it the generic resample path fails on the
    577-position shape."""
    raw = _load_raw_checkpoint(weights_path)
    raw, dropped_head = _drop_prefixes(raw, ("dino_head.",))
    raw = _strip_prefix(raw, "backbone.")
    logger.info("[%s] dropped dino_head.* (%d keys); 'mask_token' is kept for the timm filter.",
                spec.key, len(dropped_head))
    return _finish_gastronet(spec, raw)


def _finish_gastronet(spec: BackboneSpec, filtered_raw: dict) -> torch.nn.Module:
    from timm.models.vision_transformer import checkpoint_filter_fn as vit_filter

    model = timm.create_model(
        spec.timm_arch, pretrained=False, num_classes=0, dynamic_img_size=True, img_size=336,
    )
    filtered = vit_filter(filtered_raw, model)
    excused = _strict_load_with_exceptions(model, filtered, allowed_missing=[], context=spec.key)
    assert not excused
    return model


def build_timm_backbone(
    spec: BackboneSpec,
    input_hw: tuple[int, int],
    weights_path: Path,
) -> torch.nn.Module:
    """Instantiate one of the timm-based backbones and load it strictly.

    input_hw: (H, W) of the training/eval resolution; weights_path: absolute path to the weights file.
    """
    weights_path = Path(weights_path)

    if spec.key == "gastronet5m_dinov2_vitb14":
        return _build_gastronet(spec, weights_path)

    # All other ViT cases: different exception prefixes per checkpoint.
    drop_prefixes_by_key = {
        "mae_vitb16": ("decoder_", "mask_token"),
        "endovit": ("decoder_", "mask_token"),
        "dinov2_vitb14_generic": (),  # mask_token is removed by _convert_dinov2 itself
        "dinov2_vits14_surgenetxl": ("dino_head.",),
        "dinov2_vitb14_surgenetxl": (),
        "dinov2_vitl14_surgenetxl": ("dino_head.", "ibot_head."),
        "dinov2_vits14_reg4_generic": (),  # flat, no head remainder
        "dinov2_vitb14_reg4_generic": (),
        "dinov2_vitl14_reg4_generic": (),
        "dinov2_vitg14_reg4_generic": (),
    }
    if spec.key not in drop_prefixes_by_key:
        raise KeyError(f"No timm load path defined for {spec.key!r}.")
    return _build_vit_generic(spec, weights_path, drop_prefixes_by_key[spec.key])
