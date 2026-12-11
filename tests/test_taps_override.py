"""`backbone.taps` override (layer sweep).

The CPU part tests `resolve_taps_override`/`tap_modules_for` as pure functions; the GPU part builds one real backbone and needs weights.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from frozen_backbones.fm.registry import REGISTRY, resolve_taps_override, tap_modules_for


# ============================================================================
# CPU: resolve_taps_override
# ============================================================================


def test_resolve_taps_override_none_bleibt_none():
    assert resolve_taps_override(None, 4) is None


def test_resolve_taps_override_laenge_1_wird_auf_n_levels_aufgefuellt():
    assert resolve_taps_override([6], 4) == [6, 6, 6, 6]
    # Other n_levels than 4 take the same path; the function is not fixed to four levels.
    assert resolve_taps_override([6], 2) == [6, 6]


def test_resolve_taps_override_laenge_n_levels_woertlich_uebernommen():
    assert resolve_taps_override([3, 6, 9, 12], 4) == [3, 6, 9, 12]
    # Bewusst NICHT identisch mit spread_taps(12) formuliert, um zu zeigen, dass
    # ein abweichender, aber laengenrichtiger Satz genauso woertlich durchgeht.
    assert resolve_taps_override([1, 2, 3, 4], 4) == [1, 2, 3, 4]


@pytest.mark.parametrize("taps", [[], [1, 2], [1, 2, 3], [1, 2, 3, 4, 5]])
def test_resolve_taps_override_andere_laengen_werfen_value_error(taps):
    """Lengths 0/2/3/5 at n_levels=4 raise: only 1 or n_levels are valid."""
    with pytest.raises(ValueError, match=r"has length"):
        resolve_taps_override(taps, 4)


def test_tap_modules_for_1_indiziert_auf_0_indizierte_blocks():
    assert tap_modules_for([6]) == ["blocks.5"]
    assert tap_modules_for([3, 6, 9, 12]) == ["blocks.2", "blocks.5", "blocks.8", "blocks.11"]
    assert tap_modules_for([6, 6, 6, 6]) == ["blocks.5", "blocks.5", "blocks.5", "blocks.5"]


# ============================================================================
# GPU: EIN Fall (dinov2_vitb14_reg4_generic, patch14_bild) -- Konstruktion mit
# taps=[6] gegen den Default, plus [99] -> KeyError.
# ============================================================================

pytestmark_gpu = pytest.mark.gpu

_MODULE_DIR = Path(__file__).resolve().parent.parent
_NORM_DIR = _MODULE_DIR / "conf" / "normalization"
_FM_ROOT = Path("/workspace/foundation_models")

_KEY = "dinov2_vitb14_reg4_generic"
_GRID_HW = (36, 64)
_D_MODEL = 256


def _load_input_resolutions() -> dict:
    """input.resolution.<regime> from conf/defaults.yaml, as in test_backbone_grid.py."""
    from omegaconf import OmegaConf

    raw = OmegaConf.load(_MODULE_DIR / "conf" / "defaults.yaml")
    return {k: tuple(v) for k, v in raw.input.resolution.items()}


@pytest.mark.gpu
@pytest.mark.weights
def test_taps_override_single_tap_taps_effektiv_vier_ausgaben_kopf_identisch():
    import torch

    from frozen_backbones.fm.backbone import BaselineBackbone
    from frozen_backbones.fm.normalization import load_normalization

    spec = REGISTRY[_KEY]
    weights_path = _FM_ROOT / spec.weights
    if not weights_path.is_file():
        pytest.skip(f"Gewichtsdatei {weights_path} nicht gemountet.")

    norm_spec = load_normalization(_NORM_DIR, _KEY)
    input_hw = _load_input_resolutions()["patch14_bild"]

    bb_default = BaselineBackbone(spec, norm_spec, input_hw, _GRID_HW, _D_MODEL, weights_path)
    bb_override = BaselineBackbone(
        spec, norm_spec, input_hw, _GRID_HW, _D_MODEL, weights_path, taps=[6]
    )

    # taps_effektiv: Default folgt spread_taps(12) == [3,6,9,12] (DPT/DINOv2-
    # Konvention); der Override speist denselben Block (6) in alle vier Ebenen.
    assert bb_default.taps_effektiv == [3, 6, 9, 12]
    assert bb_override.taps_effektiv == [6, 6, 6, 6]

    bb_override.eval()
    batch = 2
    x = torch.randint(0, 256, (batch, 3, *input_hw), dtype=torch.uint8)
    with torch.no_grad():
        taps = bb_override(x)

    assert len(taps) == 4
    for t in taps:
        assert tuple(t.shape) == (batch, _D_MODEL, *_GRID_HW)
        assert torch.isfinite(t).all()

    # Kopf-Parameterzahl (tap_norms + tap_proj) identisch zum Default -- derselbe
    # architektonische Kopf, NUR der angezapfte Block wandert (40_kopf.md "Vier
    # Taps für alle"). Bewusst KEINE Ausgabegleichheits-Pruefung (die vier LN/Proj-
    # Paare bleiben unabhaengig voneinander, auch wenn sie denselben Rohblock
    # lesen -- vier verschiedene, aber gleich grosse Parametersaetze).
    def _n_head_params(bb: BaselineBackbone) -> int:
        return sum(p.numel() for p in bb.tap_norms.parameters()) + sum(
            p.numel() for p in bb.tap_proj.parameters()
        )

    assert _n_head_params(bb_override) == _n_head_params(bb_default)


@pytest.mark.gpu
@pytest.mark.weights
def test_taps_override_unbekannter_block_wirft_keyerror():
    from frozen_backbones.fm.backbone import BaselineBackbone
    from frozen_backbones.fm.normalization import load_normalization

    spec = REGISTRY[_KEY]
    weights_path = _FM_ROOT / spec.weights
    if not weights_path.is_file():
        pytest.skip(f"Gewichtsdatei {weights_path} nicht gemountet.")

    norm_spec = load_normalization(_NORM_DIR, _KEY)
    input_hw = _load_input_resolutions()["patch14_bild"]

    # [99] wird von resolve_taps_override auf [99,99,99,99] aufgefuellt (Laenge 1
    # ist gueltig) -- der Fehler entsteht ERST beim Anmelden der Hooks gegen das
    # instanziierte Modell ("blocks.98" existiert bei 12 Bloecken nicht), NICHT
    # schon in resolve_taps_override selbst. Checkpoint wird dafuer bereits
    # vollstaendig geladen (kein frueherer Abbruch).
    with pytest.raises(KeyError, match=r"blocks\.98"):
        BaselineBackbone(spec, norm_spec, input_hw, _GRID_HW, _D_MODEL, weights_path, taps=[99])
