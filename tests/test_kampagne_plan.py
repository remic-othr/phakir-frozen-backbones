"""Campaign plan: expansion of cells per posten, learning-rate modes and launch arguments."""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest

from frozen_backbones.kampagne import plan


# Expected cells per posten, written out by hand (not read back from kampagne.yaml, which would be
# circular). Total 302, including layer 72 (3 representatives x 4 taps x 6 folds).
SOLL_JE_POSTEN = {
    "suche": 80,
    "messung": 48,
    "begleiter": 96,
    "layer": 72,
    "gegenarm": 6,
}
SOLL_GESAMT = 302
assert sum(SOLL_JE_POSTEN.values()) == SOLL_GESAMT  # self-check of the fixture

_GEGENARM_R2 = {
    "dinov2_vits14_reg4_generic", "dinov2_vitb14_reg4_generic", "dinov2_vitl14_reg4_generic",
    "dinov2_vits14_surgenetxl", "dinov2_vitb14_surgenetxl", "dinov2_vitl14_surgenetxl",
}


@pytest.fixture(scope="module")
def cells_basis() -> list:
    """One expansion of the unmodified campaign file (expansion is slow because each cell loads a config)."""
    return plan.expand_all_cells(plan.load_kampagne())


# ============================================================================
# 1) --check numbers
# ============================================================================

def test_check_zellen_je_posten_matcht_soll(cells_basis):
    ist_je_posten: dict[str, int] = {}
    for c in cells_basis:
        ist_je_posten[c.posten] = ist_je_posten.get(c.posten, 0) + 1

    assert ist_je_posten == SOLL_JE_POSTEN, (
        f"Cell count per posten differs from the target: ist={ist_je_posten}, soll={SOLL_JE_POSTEN}"
    )
    assert len(cells_basis) == SOLL_GESAMT


def test_check_report_zeigt_keine_abweichung(cells_basis):
    """The check report additionally compares against the document's own `posten.soll` and `soll_gesamt`."""
    report = plan.build_check_report(plan.load_kampagne(), cells_basis)

    assert report["abweichung"] is False, report
    assert report["ist_gesamt"] == SOLL_GESAMT
    assert report["soll_gesamt_dokument"] == SOLL_GESAMT


# ============================================================================
# 2) Cell ids: unique, stable, no timestamp
# ============================================================================

def test_zellen_ids_eindeutig_und_stabil_ueber_zwei_expansionen(cells_basis):
    ids_1 = [c.id for c in cells_basis]
    ids_2 = [c.id for c in plan.expand_all_cells(plan.load_kampagne())]

    assert ids_1 == ids_2, "Two expansions give different id lists (order or content)."
    assert len(ids_1) == len(set(ids_1)), f"Duplicate cell ids: {[i for i in ids_1 if ids_1.count(i) > 1]}"


def test_zellen_ids_enthalten_keinen_zeitstempel(cells_basis):
    # Canonical timestamp format of the project (YYYYMMDDTHHMMSSZ) and a laxer fallback (8 digits in a row = date).
    verdaechtig = [c.id for c in cells_basis if re.search(r"\d{8}T\d{6}Z|\d{8}(?!\.)", c.id)]
    assert not verdaechtig, f"Cell ids with a timestamp-like pattern: {verdaechtig}"


def test_kein_alias_im_plan(cells_basis):
    assert all(c.status == "offen" for c in cells_basis), [c.id for c in cells_basis if c.status != "offen"]


# ============================================================================
# 3) Learning-rate modes
# ============================================================================

def test_suche_hat_fuenf_lernraten_je_backbone(cells_basis):
    kampagne = plan.load_kampagne()
    gitter = kampagne["lernraten_gitter"]
    assert len(gitter) == 5
    for bb in {c.backbone for c in cells_basis if c.posten == "suche"}:
        lrs = sorted(c.lr for c in cells_basis if c.posten == "suche" and c.backbone == bb)
        assert lrs == sorted(gitter), bb


def test_messung_und_gegenarm_tragen_keine_lernrate(cells_basis):
    for c in cells_basis:
        if c.posten in {"messung", "gegenarm"}:
            assert c.lr is None, c.id
            assert not any(kv.startswith("optim.lr=") for kv in c.dotlist), (c.id, c.dotlist)


def test_messung_hat_drei_seeds_je_backbone(cells_basis):
    messung = [c for c in cells_basis if c.posten == "messung"]
    assert {c.seed for c in messung} == {1, 2, 3}
    assert len({c.backbone for c in messung}) == 16
    assert "messung/mae_vitb16/s2" in {c.id for c in messung}


def test_begleiter_hat_feste_lernrate_und_sechs_folds(cells_basis):
    begleiter = [c for c in cells_basis if c.posten == "begleiter"]
    assert {c.fold for c in begleiter} == set(plan.load_kampagne()["companion_folds"])
    assert all("optim.lr=0.0001" in c.dotlist and "data.role=companion" in c.dotlist for c in begleiter)


# ============================================================================
# 4) --launch-args
# ============================================================================

def test_launch_args_suche_zelle_enthaelt_overlay_role_lr_seed(cells_basis):
    backbone = "dinov2_vitb14_generic"
    cell = next(
        c for c in cells_basis if c.posten == "suche" and c.backbone == backbone and c.seed == 1 and c.lr == 1.0e-4
    )
    assert cell.seen_images == 2_560_000, "The budget must come from conf/defaults.yaml."

    tokens = shlex.split(plan.build_launch_args(cell))
    assert f"backbone/{backbone}.yaml" in tokens
    assert "data.role=suche" in tokens
    assert "optim.lr=0.0001" in tokens
    assert "run.seed=1" in tokens
    assert not any(t.startswith("budget.seen_images=") for t in tokens), tokens
    assert not any(t.startswith("run.zelle=") for t in tokens), (
        f"build_launch_args must not append run.zelle (the launcher's job): {tokens}"
    )


def test_launch_args_messung_zelle_ohne_lernrate_mit_hinweis(capsys):
    rc = plan.main(["--zelle", "messung/mae_vitb16/s1", "--launch-args"])
    captured = capsys.readouterr()

    assert rc == 0
    tokens = shlex.split(captured.out)
    assert "backbone/mae_vitb16.yaml" in tokens
    assert "data.role=final_hidden" in tokens
    assert not any(t.startswith("optim.lr=") for t in tokens), tokens
    assert "# set optim.lr" in captured.err


def test_gegenarm_nur_die_sechs_r2_arme_mit_tokengitter_nach_backbone_overlay(cells_basis):
    gegenarm = [c for c in cells_basis if c.posten == "gegenarm"]
    assert {c.backbone for c in gegenarm} == _GEGENARM_R2
    for c in gegenarm:
        tokens = shlex.split(plan.build_launch_args(c))
        backbone_overlay = f"backbone/{c.backbone}.yaml"
        assert tokens.index(backbone_overlay) < tokens.index("gegenarm_tokengitter.yaml"), (
            f"gegenarm_tokengitter.yaml must follow the backbone overlay: {tokens}"
        )
        assert c.regime == "patch14_tokengitter"


def test_layer_zellen_tragen_companion_fold_feste_lr_backbone_taps(cells_basis):
    """Layer sweep cells: role companion, all 6 companion folds, fixed lr, `backbone.taps=[<N>]` in the dotlist."""
    kampagne = plan.load_kampagne()
    layer_cells = [c for c in cells_basis if c.posten == "layer"]
    assert len(layer_cells) == 72

    assert {c.fold for c in layer_cells} == set(kampagne["companion_folds"])
    assert {c.backbone for c in layer_cells} == set(kampagne["backbone_mengen"]["layer_vertreter"])
    # All three representatives are ViT-B with 12 blocks -> spread_taps(12) == [3,6,9,12] (registry.py::spread_taps).
    assert {c.tap for c in layer_cells} == {3, 6, 9, 12}

    # The id order is part of the contract (tap before fold); the set checks above are blind to a swap.
    assert "layer/mae_vitb16/tap3/fold_v01/s1" in {c.id for c in layer_cells}

    for c in layer_cells:
        assert f"backbone.taps=[{c.tap}]" in c.dotlist, c.dotlist
        assert "data.role=companion" in c.dotlist
        assert f"data.fold={c.fold}" in c.dotlist, c.dotlist
        assert "optim.lr=0.0001" in c.dotlist, c.dotlist


def test_launch_args_unbekannte_zelle_liefert_exit_ungleich_null(capsys):
    rc = plan.main(["--zelle", "messung/gibt_es_nicht/s1", "--launch-args"])
    captured = capsys.readouterr()

    assert rc != 0
    assert "not found" in captured.err, captured.err


# ============================================================================
# 5) Schema/defaults mirror for run.zelle
# ============================================================================
#
# Already covered generically by tests/test_config_mirror.py::test_defaults_schema_key_sets_match
# (flat dotted key set defaults.yaml == schema.yaml, run.zelle included). A quick, independent
# existence check only.

def test_run_zelle_key_existiert_in_defaults_und_schema():
    from frozen_backbones.config import defaults_schema_mirror

    module_dir = Path(__file__).resolve().parent.parent
    defaults_path = module_dir / "conf" / "defaults.yaml"
    schema_path = module_dir / "conf" / "schema.yaml"

    defaults_keys, schema_keys = defaults_schema_mirror(defaults_path, schema_path)
    assert "run.zelle" in defaults_keys
    assert "run.zelle" in schema_keys
