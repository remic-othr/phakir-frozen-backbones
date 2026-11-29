"""Inference post-processing: 100 query predictions become instances, instances become a
PhaKIR single-label PNG.

Follows Mask2Former (`mask2former_model.py`): score = class probability (softmax without the
no-object column) x mask quality (mean sigmoid inside the own binarized mask); top-k over
(query, class) pairs; logits are upsampled bilinearly BEFORE binarization (`> 0`); no minimum
area, no score threshold by default. The merge rule (`merge_to_phakir_png`) is this
benchmark's own: per pixel the higher score wins, ties go to the smaller query index.
The palette is derived from the annotation SSoT modules, not redefined here.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import torch.nn.functional as F


UpsampleDtype = Literal["bfloat16", "float32", "float16"]

_TORCH_DTYPE_BY_NAME = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float16": torch.float16,
}


@dataclass
class Instance:
    score: float
    cls: int  # model class, 0..num_classes-1 (no-object removed)
    query_idx: int
    mask: torch.Tensor  # bool [H, W], CPU


def instances_from_outputs(
    class_logits: torch.Tensor,  # [Q, K+1]
    mask_logits: torch.Tensor,  # [Q, h, w]
    *,
    top_k: int,
    out_hw: tuple[int, int],
    chunk: int,
    upsample_dtype: UpsampleDtype,
    num_classes: int,
) -> list[Instance]:
    """Turn query predictions into scored, upsampled instance masks.

    1. `scores = softmax(class_logits)[:, :-1]` (no-object column dropped).
    2. top-k over the flattened [Q*K] matrix; `query_idx = flat // K`, `cls = flat % K`.
    3. Mask quality at the NATIVE logit resolution (before upsampling):
       `(sigmoid(l) * (l > 0)).sum() / ((l > 0).sum() + 1e-6)`.
    4. `score = class_prob * mask_quality`.
    5. Upsample the LOGITS in chunks (bilinear, `align_corners=False`, `upsample_dtype`),
       then binarize with `> 0`.
    """
    q, k_plus_1 = class_logits.shape
    num_k = k_plus_1 - 1
    if num_k != num_classes:
        raise ValueError(
            f"[postprocess] class_logits has {num_k} classes (without no-object), "
            f"expected num_classes={num_classes}"
        )

    scores_full = F.softmax(class_logits, dim=-1)[:, :-1]  # [Q, K]
    flat_scores = scores_full.flatten()  # [Q*K]
    k = min(top_k, flat_scores.numel())
    topk_scores, topk_flat_idx = flat_scores.topk(k)
    query_idx = torch.div(topk_flat_idx, num_classes, rounding_mode="floor")
    cls_idx = topk_flat_idx % num_classes

    selected_mask_logits = mask_logits[query_idx]  # [k, h, w], native resolution

    pred_masks_native = selected_mask_logits > 0
    quality_numer = (torch.sigmoid(selected_mask_logits) * pred_masks_native).sum(dim=(-2, -1))
    quality_denom = pred_masks_native.sum(dim=(-2, -1)).to(selected_mask_logits.dtype) + 1e-6
    mask_quality = quality_numer / quality_denom

    final_scores = topk_scores * mask_quality

    torch_dtype = _TORCH_DTYPE_BY_NAME[upsample_dtype]
    out_h, out_w = out_hw
    upsampled_bin = torch.empty((k, out_h, out_w), dtype=torch.bool)

    for start in range(0, k, chunk):
        end = min(start + chunk, k)
        block = selected_mask_logits[start:end].unsqueeze(1).to(torch_dtype)  # [c,1,h,w]
        block_up = F.interpolate(
            block, size=(out_h, out_w), mode="bilinear", align_corners=False
        )
        upsampled_bin[start:end] = (block_up.squeeze(1) > 0).cpu()

    # `.tolist()` reads each tensor once (one device sync instead of `k` with per-element
    # `.item()`) and yields the same Python scalars.
    final_scores_list = final_scores.tolist()
    cls_idx_list = cls_idx.tolist()
    query_idx_list = query_idx.tolist()

    instances: list[Instance] = []
    for i in range(k):
        instances.append(
            Instance(
                score=float(final_scores_list[i]),
                cls=int(cls_idx_list[i]),
                query_idx=int(query_idx_list[i]),
                mask=upsampled_bin[i],
            )
        )
    return instances


def build_palette_from_model_ids() -> dict[int, tuple[int, int]]:
    """Model class (0..18) -> (R,G) palette color, derived from
    `frozen_backbones.annotations.class_mapping.model_to_palette_class_id` and
    `frozen_backbones.annotations.masks.PHAKIR_COLOR_TO_CLASS` (inverted). There is deliberately no
    fallback palette table (palette and internal IDs are off by one)."""
    from frozen_backbones.annotations.class_mapping import (
        NUM_PHAKIR_CLASSES,
        model_to_palette_class_id,
    )
    from frozen_backbones.annotations.masks import PHAKIR_COLOR_TO_CLASS

    palette_id_to_rg = {v: k for k, v in PHAKIR_COLOR_TO_CLASS.items()}
    return {
        model_id: palette_id_to_rg[model_to_palette_class_id(model_id)]
        for model_id in range(NUM_PHAKIR_CLASSES)
    }


def filter_by_score(instances: list[Instance], score_min: float | None) -> list[Instance]:
    """Score threshold before merging (`eval.merge_score_min`). `None` returns `instances`
    unchanged (same object); otherwise only instances with `score >= score_min` remain. Affects
    only the PNG (DSC/HD95); the mAP path still receives the unfiltered list."""
    if score_min is None:
        return instances
    return [inst for inst in instances if inst.score >= float(score_min)]


def merge_to_phakir_png(
    instances: list[Instance], out_hw: tuple[int, int], palette: dict[int, tuple[int, int]]
) -> np.ndarray:
    """Paint instances into a PhaKIR PNG. Paint order: score descending, ties by smaller query
    index (sort key `(-score, query_idx)`). Only unoccupied pixels are set; an instance with no
    pixels left gets no instance ID. B-channel IDs run 1..N per class; more than 255 instances
    of one class in a frame is an error (uint8 channel)."""
    out_h, out_w = out_hw
    canvas = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    occupied = np.zeros((out_h, out_w), dtype=bool)

    ordered = sorted(instances, key=lambda inst: (-inst.score, inst.query_idx))
    per_class_counter: dict[int, int] = {}

    for inst in ordered:
        mask_np = inst.mask.numpy() if isinstance(inst.mask, torch.Tensor) else inst.mask
        # `mask_np` is False outside its own bounding box, so restricting all reads and writes
        # to the box changes no output pixel; it only avoids full-canvas operations per instance.
        rows = np.any(mask_np, axis=1)
        if not rows.any():
            continue  # empty mask
        r0, r1 = np.flatnonzero(rows)[[0, -1]]
        cols = np.any(mask_np[r0 : r1 + 1], axis=0)
        c0, c1 = np.flatnonzero(cols)[[0, -1]]

        mask_crop = mask_np[r0 : r1 + 1, c0 : c1 + 1]
        occupied_crop = occupied[r0 : r1 + 1, c0 : c1 + 1]
        avail_crop = mask_crop & (~occupied_crop)
        if not avail_crop.any():
            continue
        if inst.cls not in palette:
            raise ValueError(f"[postprocess] model class {inst.cls} is not in the palette")
        r, g = palette[inst.cls]
        count = per_class_counter.get(inst.cls, 0) + 1
        if count > 255:
            raise ValueError(
                f"[postprocess] class {inst.cls} has > 255 instances in this frame; "
                "the uint8 B channel cannot encode that."
            )
        per_class_counter[inst.cls] = count
        canvas[r0 : r1 + 1, c0 : c1 + 1, 0][avail_crop] = r
        canvas[r0 : r1 + 1, c0 : c1 + 1, 1][avail_crop] = g
        canvas[r0 : r1 + 1, c0 : c1 + 1, 2][avail_crop] = count
        occupied[r0 : r1 + 1, c0 : c1 + 1][avail_crop] = True

    return canvas


def write_png(path: str, rgb: np.ndarray) -> None:
    """Write an RGB array as PNG (converted to BGR for OpenCV)."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), bgr)
    if not ok:
        raise OSError(f"[postprocess] cv2.imwrite failed: {path}")


def read_png(path: str) -> np.ndarray:
    """Counterpart of `write_png`."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"[postprocess] cannot read PNG: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_official_layout(
    pred_rgb_by_frame: Iterable[tuple[str, str, np.ndarray]],
    root: Path,
    team: str,
    *,
    subdir: str = "0",
) -> Path:
    """Write prediction PNGs in the PhaKIR challenge layout:

        <root>/instrument_segmentation/<team>/<Video_XX>/<Video_XX>_Masks/<subdir>/frame_<frame_id>.png

    `pred_rgb_by_frame` yields `(video, frame_id, rgb)` triples: `video` in display format
    (`"Video_06"`), `frame_id` as digits without the `frame_` prefix, `rgb` as HxWx3 uint8 in
    RGB order. Returns `root`.
    """
    root = Path(root)
    for video, frame_id, rgb in pred_rgb_by_frame:
        pred_dir = root / "instrument_segmentation" / team / video / f"{video}_Masks" / subdir
        pred_dir.mkdir(parents=True, exist_ok=True)
        write_png(str(pred_dir / f"frame_{frame_id}.png"), np.ascontiguousarray(rgb, dtype=np.uint8))
    return root
