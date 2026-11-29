"""Normalisation loading: all 18 registry entries, MissingNormalizationError on a missing file or field, the 0-1 path, and value equality of the on-disk `normalization.json` files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from frozen_backbones.fm.normalization import (
    MissingNormalizationError,
    load_normalization,
    normalize,
)
from frozen_backbones.fm.registry import REGISTRY


_NORM_DIR = Path(__file__).resolve().parent.parent / "conf" / "normalization"
_FM_ROOT = Path("/workspace/foundation_models")

_DISK_FILES = {
    "dinov2_vitb14_generic": _FM_ROOT / "dinov2_vitb14_generic" / "normalization.json",
    "mae_vitb16": _FM_ROOT / "mae_vitb16" / "normalization.json",
    "dinov2_vits14_reg4_generic": _FM_ROOT / "dinov2_reg4_generic" / "vits14" / "normalization.json",
    "dinov2_vitb14_reg4_generic": _FM_ROOT / "dinov2_reg4_generic" / "vitb14" / "normalization.json",
    "dinov2_vitl14_reg4_generic": _FM_ROOT / "dinov2_reg4_generic" / "vitl14" / "normalization.json",
    "dinov2_vitg14_reg4_generic": _FM_ROOT / "dinov2_reg4_generic" / "vitg14" / "normalization.json",
    "dinov3_vits16_generic": _FM_ROOT / "dinov3_generic" / "vits16" / "normalization.json",
    "dinov3_vitb16_generic": _FM_ROOT / "dinov3_generic" / "vitb16" / "normalization.json",
    "dinov3_vitl16_generic": _FM_ROOT / "dinov3_generic" / "vitl16" / "normalization.json",
    "dinov3_vith16plus_generic": _FM_ROOT / "dinov3_generic" / "vith16plus" / "normalization.json",
    "gastronet5m_dinov2_vitb14": _FM_ROOT / "gastronet5m_dinov2_vitb14" / "normalization.json",
}


@pytest.mark.parametrize("key", sorted(REGISTRY.keys()))
def test_load_all_18(key):
    spec = load_normalization(_NORM_DIR, key)
    assert len(spec.mean) == 3
    assert len(spec.std) == 3
    assert spec.input_scale in ("0-1", "0-255")
    assert spec.belegstatus in ("belegt", "plausibel, nicht belegt")


def test_missing_file_raises(tmp_path):
    with pytest.raises(MissingNormalizationError):
        load_normalization(tmp_path, "does_not_exist")


@pytest.mark.parametrize("missing_field", ["mean", "std", "input_scale"])
def test_missing_field_raises(tmp_path, missing_field):
    payload = {
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "input_scale": "0-1",
        "source": "test",
        "belegstatus": "belegt",
    }
    del payload[missing_field]
    (tmp_path / "broken_key.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(MissingNormalizationError):
        load_normalization(tmp_path, "broken_key")


def test_unknown_input_scale_raises(tmp_path):
    payload = {
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
        "input_scale": "unbekannt",
        "source": "test",
        "belegstatus": "belegt",
    }
    (tmp_path / "broken_key.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_normalization(tmp_path, "broken_key")


def test_0_255_pfad_rechnet_auf_rohskala():
    # The 0-255 input path is not used by any registry entry but is still supported by normalize(),
    # so it is checked on a hand-built NormalizationSpec.
    from frozen_backbones.fm.normalization import NormalizationSpec

    spec = NormalizationSpec(
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        input_scale="0-255",
        source="test",
        belegstatus="belegt",
    )
    x = torch.full((1, 3, 2, 2), 123, dtype=torch.uint8)
    y = normalize(x, spec)
    # (123 - 123.675) / 58.395 auf ROHSKALA — kein /255 vorher.
    expected_r = (123.0 - 123.675) / 58.395
    assert torch.allclose(y[0, 0], torch.full((2, 2), expected_r), atol=1e-5)


def test_0_1_pfad_teilt_durch_255():
    spec = load_normalization(_NORM_DIR, "dinov2_vitb14_generic")
    assert spec.input_scale == "0-1"
    x = torch.full((1, 3, 2, 2), 255, dtype=torch.uint8)
    y = normalize(x, spec)
    expected_r = (1.0 - 0.485) / 0.229
    assert torch.allclose(y[0, 0], torch.full((2, 2), expected_r), atol=1e-5)


@pytest.mark.weights
@pytest.mark.parametrize("key", sorted(_DISK_FILES.keys()))
def test_wertgleichheit_gegen_plattendatei(key):
    if not _DISK_FILES[key].is_file():
        pytest.skip(f"Plattendatei {_DISK_FILES[key]} nicht gemountet (kein :ro-Zugriff in diesem Lauf).")
    mod_spec = load_normalization(_NORM_DIR, key)
    with open(_DISK_FILES[key], encoding="utf-8") as f:
        disk_raw = json.load(f)
    assert mod_spec.mean == disk_raw["mean"]
    assert mod_spec.std == disk_raw["std"]
    assert mod_spec.input_scale == disk_raw["input_scale"]
