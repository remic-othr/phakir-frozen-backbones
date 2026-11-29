"""Per-backbone normalization registry (`<normalization_dir>/<key>.json`).

Each file carries mean, std, input_scale ("0-1" | "0-255"), source, belegstatus ("belegt" | "plausibel, nicht belegt")
and an optional note. Normalization is never hard-coded: a missing file or a missing mean/std/input_scale is a hard
failure, there is no silent default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


_VALID_BELEGSTATUS = ("belegt", "plausibel, nicht belegt")
_VALID_INPUT_SCALES = ("0-1", "0-255")


class MissingNormalizationError(RuntimeError):
    """No complete normalization entry exists for a backbone key (missing file or missing mean/std/input_scale)."""


@dataclass(frozen=True)
class NormalizationSpec:
    mean: list[float]
    std: list[float]
    input_scale: str  # "0-1" | "0-255"
    source: str
    belegstatus: str  # "belegt" | "plausibel, nicht belegt"
    note: str | None = None

    def log_line(self) -> str:
        """Effective values for the training log."""
        note_part = f" note={self.note!r}" if self.note else ""
        return (
            f"normalization: mean={self.mean} std={self.std} "
            f"input_scale={self.input_scale} belegstatus={self.belegstatus}{note_part} "
            f"source={self.source}"
        )


def load_normalization(normalization_dir: str | Path, key: str) -> NormalizationSpec:
    """Load `<normalization_dir>/<key>.json`.

    Raises MissingNormalizationError if the file or one of mean/std/input_scale is missing, and ValueError for an
    unknown input_scale or belegstatus value.
    """
    path = Path(normalization_dir) / f"{key}.json"
    if not path.is_file():
        raise MissingNormalizationError(
            f"No normalization entry for backbone key {key!r}: file {path} does not exist. "
            f"No silent default allowed."
        )
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    missing = [field for field in ("mean", "std", "input_scale") if field not in raw]
    if missing:
        raise MissingNormalizationError(
            f"Normalization file {path} is missing required field(s) {missing} "
            f"for backbone key {key!r}. No silent default allowed."
        )

    if raw["input_scale"] not in _VALID_INPUT_SCALES:
        raise ValueError(
            f"Unknown input_scale={raw['input_scale']!r} in {path} (allowed: {_VALID_INPUT_SCALES})."
        )
    belegstatus = raw.get("belegstatus")
    if belegstatus not in _VALID_BELEGSTATUS:
        raise ValueError(
            f"Unknown belegstatus={belegstatus!r} in {path} (allowed: {_VALID_BELEGSTATUS})."
        )

    return NormalizationSpec(
        mean=list(raw["mean"]),
        std=list(raw["std"]),
        input_scale=raw["input_scale"],
        source=raw.get("source", ""),
        belegstatus=belegstatus,
        note=raw.get("note"),
    )


def normalize(images_uint8: torch.Tensor, spec: NormalizationSpec) -> torch.Tensor:
    """images_uint8: [B,3,H,W], uint8 (or already float on 0..255).

    input_scale "0-1": divide by 255, then (x-mean)/std. input_scale "0-255": (x-mean)/std directly on the raw
    scale. Returns float.
    """
    x = images_uint8.float() if images_uint8.dtype == torch.uint8 else images_uint8

    mean = torch.as_tensor(spec.mean, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.as_tensor(spec.std, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)

    if spec.input_scale == "0-1":
        x = x / 255.0
        return (x - mean) / std
    elif spec.input_scale == "0-255":
        return (x - mean) / std
    else:  # pragma: no cover  (validated in load_normalization)
        raise ValueError(f"Unknown input_scale={spec.input_scale!r}")
