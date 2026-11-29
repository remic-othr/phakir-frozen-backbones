"""All 18 backbones: norm modules stay in `.eval()` after `model.train()`."""

from __future__ import annotations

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
_GRID_HW = (36, 64)
_D_MODEL = 256


def _load_input_resolutions() -> dict:
    """input.resolution.<regime> from conf/defaults.yaml."""
    raw = OmegaConf.load(_MODULE_DIR / "conf" / "defaults.yaml")
    return {k: tuple(v) for k, v in raw.input.resolution.items()}


_RESOLUTIONS = _load_input_resolutions()
_DEFAULT_REGIME_BY_PATCH_REGIME = {"patch14": "patch14_bild", "patch16": "patch16"}


def _weights_path(spec) -> Path:
    root = _FM_LEGACY if spec.weights_root == "fm_weights_legacy" else _FM_ROOT
    return root / spec.weights


def _build(key: str) -> BaselineBackbone:
    spec = REGISTRY[key]
    weights_path = _weights_path(spec)
    if not weights_path.is_file():
        pytest.skip(f"Gewichtsdatei {weights_path} nicht gemountet.")
    norm_spec = load_normalization(_NORM_DIR, key)
    regime = _DEFAULT_REGIME_BY_PATCH_REGIME[spec.patch_regime]
    input_hw = _RESOLUTIONS[regime]
    return BaselineBackbone(spec, norm_spec, input_hw, _GRID_HW, _D_MODEL, weights_path)


@pytest.mark.parametrize("key", sorted(REGISTRY.keys()))
def test_norm_modules_stay_eval_after_train(key):
    bb = _build(key)
    bb.freeze("frozen")

    bb.train(True)

    norm_modules = bb.norm_modules()
    assert len(norm_modules) > 0, f"[{key}] norm_modules() liefert keine Treffer."
    for m in norm_modules:
        assert m.training is False, (
            f"[{key}]: norm module {type(m).__name__} is not in .eval() after model.train()."
        )

    # Gegenprobe OHNE die Substring-Heuristik: norm_modules() erkennt Klassen ueber
    # "Norm" im Namen. Ein Modul, das die Heuristik uebersieht, wuerde in der obigen
    # Schleife nie geprueft — deshalb hier eine unabhaengige, isinstance-basierte
    # Typliste als Untermenge geprueft (jede getypte Norm-Instanz MUSS in
    # norm_modules() auftauchen, sonst wuerde sie nie auf .eval() gesetzt).
    typed_norms = {
        id(m) for m in bb.backbone.modules()
        if isinstance(m, (
            torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d,
            torch.nn.SyncBatchNorm, torch.nn.GroupNorm, torch.nn.LayerNorm,
            torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d,
        ))
    }
    found_ids = {id(m) for m in norm_modules}
    missed = typed_norms - found_ids
    assert not missed, (
        f"[{key}]: {len(missed)} Norm-Modul(e) mit bekanntem isinstance-Typ "
        f"werden von norm_modules() NICHT erfasst (Substring-Heuristik luecknehaft) "
        f"und blieben damit ungeprueft."
    )
    # tap_norms (ausserhalb backbone) sollen dagegen dem Trainingsmodus folgen —
    # sie sind Teil des neu gelernten Kopfraums, keine FM-Norm.
    for tn in bb.tap_norms:
        assert tn.training is True
