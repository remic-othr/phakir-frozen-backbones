"""All 18 backbones yield four taps [B,256,36,64] under their registered input regimes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from frozen_backbones.fm.backbone import BaselineBackbone
from frozen_backbones.fm.normalization import load_normalization
from frozen_backbones.fm.registry import REGISTRY


pytestmark = [pytest.mark.gpu, pytest.mark.weights]

_MODULE_DIR = Path(__file__).resolve().parent.parent
_NORM_DIR = _MODULE_DIR / "conf" / "normalization"
_FM_ROOT = Path("/workspace/foundation_models")
_FM_LEGACY = Path("/workspace/fm_weights")
_FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "tap_module.json"

_GRID_HW = (36, 64)
_D_MODEL = 256


def _load_input_resolutions() -> dict:
    """Read input.resolution.<regime> from conf/defaults.yaml instead of duplicating the resolutions."""
    raw = OmegaConf.load(_MODULE_DIR / "conf" / "defaults.yaml")
    return {k: tuple(v) for k, v in raw.input.resolution.items()}


_INPUT_HW = _load_input_resolutions()  # {"patch14_bild": (574,1022), "patch14_tokengitter": (504,896), "patch16": (576,1024), ...}
_BASE_REGIMES_BY_PATCH_REGIME = {"patch16": ["patch16"], "patch14": ["patch14_bild", "patch14_tokengitter"]}
# Image-size axis: the extra regimes (x15/nativ) are parametrised only for three representative
# backbones (mae_vitb16, dinov2_vitb14_reg4_generic, dinov3_vitb16_generic), not all 18, because
# checkpoint loading dominates run time. Each key only gets rungs matching its own patch regime.
_F9_VERTRETER = {"mae_vitb16", "dinov2_vitb14_reg4_generic", "dinov3_vitb16_generic"}
_EXTRA_REGIMES_BY_PATCH_REGIME = {
    "patch16": ["patch16_x15", "patch16_nativ"],
    "patch14": ["patch14_x15", "patch14_nativ"],
}


def _regimes_for_key(key: str) -> list[str]:
    patch_regime = REGISTRY[key].patch_regime
    regimes = list(_BASE_REGIMES_BY_PATCH_REGIME[patch_regime])
    if key in _F9_VERTRETER:
        regimes += _EXTRA_REGIMES_BY_PATCH_REGIME[patch_regime]
    return regimes


_PARAMS = [
    (key, regime)
    for key in sorted(REGISTRY.keys())
    for regime in _regimes_for_key(key)
]
_PARAM_IDS = [f"{key}-{regime}" for key, regime in _PARAMS]


def _weights_path(spec) -> Path:
    root = _FM_LEGACY if spec.weights_root == "fm_weights_legacy" else _FM_ROOT
    return root / spec.weights


def _load_fixture() -> dict:
    if not _FIXTURE_PATH.is_file():
        pytest.fail(
            f"Fixture {_FIXTURE_PATH} fehlt — erst einfrieren (Modulliste je Backbone), "
            f"dann testen."
        )
    with open(_FIXTURE_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def tap_fixture():
    return _load_fixture()


@pytest.mark.parametrize("key,regime", _PARAMS, ids=_PARAM_IDS)
def test_backbone_four_taps(key, regime, tap_fixture):
    spec = REGISTRY[key]
    weights_path = _weights_path(spec)
    if not weights_path.is_file():
        pytest.skip(f"Gewichtsdatei {weights_path} nicht gemountet.")

    norm_spec = load_normalization(_NORM_DIR, key)
    input_hw = _INPUT_HW[regime]

    bb = BaselineBackbone(spec, norm_spec, input_hw, _GRID_HW, _D_MODEL, weights_path)
    bb.eval()

    batch = 2
    x = torch.randint(0, 256, (batch, 3, *input_hw), dtype=torch.uint8)
    with torch.no_grad():
        taps = bb(x)

    assert len(taps) == 4
    for t in taps:
        assert tuple(t.shape) == (batch, _D_MODEL, *_GRID_HW)
        assert torch.isfinite(t).all()

    # Rohformen VOR der Interpolation gegen die Fixture (Regressionsschutz), je Regime.
    assert key in tap_fixture, f"{key} fehlt in tap_module.json — Fixture nachziehen."
    assert regime in tap_fixture[key]["regimes"], (
        f"{key}/{regime} fehlt in tap_module.json — Fixture nachziehen."
    )
    expected_raw = tap_fixture[key]["regimes"][regime]["raw_shapes"]

    patch_size = 14 if spec.patch_regime == "patch14" else 16
    native_gh, native_gw = input_hw[0] // patch_size, input_hw[1] // patch_size
    expected_tokens = native_gh * native_gw + spec.num_prefix_tokens

    for tap_name in spec.tap_modules:
        raw = bb._hook_outputs[tap_name]
        # Arithmetisch statt nur fixture-verglichen (sonst waere der Test bei einer
        # aus demselben Code erzeugten Fixture tautologisch): Token-Zahl = natives
        # Gitter (input_hw // patch_size je Achse) + num_prefix_tokens.
        assert raw.shape[1] == expected_tokens, (
            f"[{key}/{regime}] Tap {tap_name}: {raw.shape[1]} Token, erwartet "
            f"{native_gh}x{native_gw}+{spec.num_prefix_tokens}={expected_tokens}."
        )
        assert list(raw.shape[1:]) == expected_raw[tap_name][1:], (
            f"[{key}/{regime}] Rohform von Tap {tap_name} hat sich veraendert: "
            f"jetzt {list(raw.shape)}, Fixture {expected_raw[tap_name]}."
        )

    describe_lines = bb.describe()
    assert any(line.startswith("normalization:") for line in describe_lines)


def test_missing_normalization_raises_for_unknown_key():
    from frozen_backbones.fm.normalization import MissingNormalizationError

    with pytest.raises(MissingNormalizationError):
        load_normalization(_NORM_DIR, "kein_registrierter_schluessel")


@pytest.mark.parametrize(
    "key,wrong_regime",
    [
        ("dinov3_vits16_generic", "patch14_bild"),  # loader=hf_dinov3
        ("dinov3_vits16_surgenetxl", "patch14_bild"),  # loader=fb_vit
        ("dinov2_vits14_reg4_generic", "patch16"),  # loader=timm
    ],
    ids=[
        "patch16-hf_dinov3_unter_patch14_bild",
        "patch16-fb_vit_unter_patch14_bild",
        "patch14-timm_unter_patch16",
    ],
)
def test_divisibility_guard_rejects_mismatched_regime(key, wrong_regime):
    """A patch-16 backbone at 574x1022 or a patch-14 backbone at 576x1024 must not silently build a wrong grid."""
    spec = REGISTRY[key]
    weights_path = _weights_path(spec)
    if not weights_path.is_file():
        pytest.skip(f"Gewichtsdatei {weights_path} nicht gemountet.")

    norm_spec = load_normalization(_NORM_DIR, key)
    input_hw = _INPUT_HW[wrong_regime]

    bb = BaselineBackbone(spec, norm_spec, input_hw, _GRID_HW, _D_MODEL, weights_path)
    bb.eval()

    x = torch.randint(0, 256, (1, 3, *input_hw), dtype=torch.uint8)
    with pytest.raises(AssertionError, match=r"patch.size"):
        with torch.no_grad():
            bb(x)
