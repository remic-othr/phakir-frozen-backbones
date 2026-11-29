"""Campaign plan: expansion of cells per posten, blocking rules and launch arguments."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from frozen_backbones.kampagne import plan


# Expected cells per posten, hard-coded from the registered run table (not read back from
# kampagne.yaml, which would be circular). Total 372, including layer 72 (3 representatives x
# 4 taps x 6 folds) and aufloesung 6.
A9_SOLL_JE_POSTEN = {
    "vorlauf": 18,
    "vorlauf_lr": 15,
    "suche": 90,
    "messung": 54,
    "begleiter": 108,
    "layer": 72,
    "gegenarm": 9,
    "aufloesung": 6,
}
A9_SOLL_GESAMT = 372
assert sum(A9_SOLL_JE_POSTEN.values()) == A9_SOLL_GESAMT  # Selbstpruefung der Fixture


@pytest.fixture(scope="module")
def cells_basis() -> list:
    """One expansion of the unmodified campaign file, shared by tests that need exactly that state (expansion is slow because each open cell loads a config)."""
    return plan.expand_all_cells(plan.load_kampagne())


def _kampagne_leer() -> dict:
    """Copy of the campaign file with emptied results, for the blocking-logic tests."""
    k = copy.deepcopy(plan.load_kampagne())
    k["ergebnisse"]["beste_lernrate"] = {}
    k["ergebnisse"]["budget_seen_images_final"] = None
    return k


@pytest.fixture(scope="module")
def kampagne_leer() -> dict:
    return _kampagne_leer()


@pytest.fixture(scope="module")
def cells_leer(kampagne_leer) -> list:
    return plan.expand_all_cells(kampagne_leer)


# ============================================================================
# 1) --check-Zahlen
# ============================================================================

def test_check_zellen_je_posten_matcht_a9(cells_basis):
    cells = cells_basis

    ist_je_posten: dict[str, int] = {}
    for c in cells:
        ist_je_posten[c.posten] = ist_je_posten.get(c.posten, 0) + 1

    assert ist_je_posten == A9_SOLL_JE_POSTEN, (
        f"Zellenzahl je Posten weicht vom Soll ab: ist={ist_je_posten}, "
        f"soll={A9_SOLL_JE_POSTEN}"
    )
    assert len(cells) == A9_SOLL_GESAMT


def test_check_report_zeigt_keine_abweichung(cells_basis):
    """The check report additionally compares against the document's own `posten.soll` and `soll_gesamt`."""
    kampagne = plan.load_kampagne()
    report = plan.build_check_report(kampagne, cells_basis)

    assert report["abweichung"] is False, report
    assert report["ist_gesamt"] == A9_SOLL_GESAMT
    assert report["soll_gesamt_dokument"] == A9_SOLL_GESAMT


# ============================================================================
# 2) Zellen-IDs: eindeutig, stabil, ohne Zeitstempel
# ============================================================================

def test_zellen_ids_eindeutig_und_stabil_ueber_zwei_expansionen(cells_basis):
    ids_1 = [c.id for c in cells_basis]
    ids_2 = [c.id for c in plan.expand_all_cells(plan.load_kampagne())]

    assert ids_1 == ids_2, "Zwei Expansionen liefern unterschiedliche ID-Listen (Reihenfolge/Inhalt)."
    assert len(ids_1) == len(set(ids_1)), (
        f"Doppelte Zellen-IDs: {[i for i in ids_1 if ids_1.count(i) > 1]}"
    )


def test_zellen_ids_enthalten_keinen_zeitstempel(cells_basis):
    ids = [c.id for c in cells_basis]
    # Kanonisches Zeitstempelformat des Projekts (YYYYMMDDTHHMMSSZ)
    # und ein laxerer Fallback (8 aufeinanderfolgende Ziffern = Datum).
    verdaechtig = [i for i in ids if any(ch.isdigit() for ch in i) and
                   __import__("re").search(r"\d{8}T\d{6}Z|\d{8}(?!\.)", i)]
    assert not verdaechtig, f"Zellen-IDs mit zeitstempelartigem Muster: {verdaechtig}"


# ============================================================================
# 3) Blockade-Logik
# ============================================================================

def _messung_ids(cells: list, backbone: str) -> set[str]:
    return {c.id for c in cells if c.posten == "messung" and c.backbone == backbone}


def test_ohne_beste_lernrate_sind_alle_messung_zellen_blockiert(cells_leer):
    """Without `ergebnisse.beste_lernrate` every messung cell is blocked."""
    messung_cells = [c for c in cells_leer if c.posten == "messung"]
    assert len(messung_cells) == A9_SOLL_JE_POSTEN["messung"]
    assert all(c.blockiert for c in messung_cells), (
        f"Offene messung-Zellen trotz leerer beste_lernrate: "
        f"{[c.id for c in messung_cells if not c.blockiert]}"
    )


def test_beste_lernrate_oeffnet_genau_die_drei_messung_zellen_dieses_backbones(cells_leer, kampagne_leer):
    """A best learning rate opens exactly this backbone's cells (3 messung + 2 aufloesung); a global before/after set comparison shows nothing else opens."""
    backbone = "dinov3_vitb16_generic"
    kampagne_orig = kampagne_leer
    assert backbone in kampagne_orig["backbone_mengen"]["lernraten_vertreter"], (
        f"Testannahme verletzt: {backbone} ist kein lernraten_vertreter mehr -- "
        f"erwartete Kopplung (messung+aufloesung) entfaellt."
    )

    offen_vorher = {c.id for c in cells_leer if not c.blockiert}

    kampagne_a = copy.deepcopy(kampagne_orig)
    kampagne_a["ergebnisse"]["beste_lernrate"][backbone] = 1.0e-4
    cells_nachher = plan.expand_all_cells(kampagne_a)
    offen_nachher = {c.id for c in cells_nachher if not c.blockiert}

    neu_offen = offen_nachher - offen_vorher
    # 5 Zellen: 3x messung (alle Seeds eigenstaendig) + 2x aufloesung.
    erwartet = {f"messung/{backbone}/s{s}" for s in (1, 2, 3)} | {
        f"aufloesung/{backbone}/{sprosse}/s1" for sprosse in ("x15", "nativ")
    }
    assert neu_offen == erwartet, (
        f"Neu geoeffnete Zellen nach beste_lernrate.{backbone}: {sorted(neu_offen)}, "
        f"erwartet: {sorted(erwartet)}"
    )
    assert offen_vorher - offen_nachher == set(), "beste_lernrate darf keine Zelle SCHLIESSEN."

    by_id = {c.id: c for c in cells_nachher}
    for s_ in (2, 3):
        assert by_id[f"messung/{backbone}/s{s_}"].status == "offen"


@pytest.mark.slow
@pytest.mark.parametrize(
    "backbone,achse",
    [
        ("dinov2_vitg14_reg4_generic", "dinov2"),
        ("dinov3_vith16plus_generic", "dinov3"),
    ],
)
def test_gestufte_spitze_bleibt_blockiert_bis_freigabe_spitze(backbone: str, achse: str):
    """For staged top backbones (ViT-g/H+) the messung cells stay blocked until `freigabe_spitze.<achse>` is true."""
    kampagne_orig = _kampagne_leer()

    kampagne_b = copy.deepcopy(kampagne_orig)
    kampagne_b["ergebnisse"]["beste_lernrate"][backbone] = 1.0e-4
    cells_b = plan.expand_all_cells(kampagne_b)
    messung_b = [c for c in cells_b if c.posten == "messung" and c.backbone == backbone]
    assert len(messung_b) == 3
    for c in messung_b:
        assert c.blockiert, f"{c.id}: sollte trotz beste_lernrate blockiert sein (gestufte Freigabe)."
        assert "staged release" in c.status and "freigabe_spitze" in c.status, (
            f"{c.id}: blockiert aus dem falschen Grund: {c.status!r} "
            f"(erwartet den Grund der gestuften Freigabe, nicht z.B. fehlende Lernrate)."
        )

    kampagne_b2 = copy.deepcopy(kampagne_b)
    kampagne_b2["ergebnisse"]["freigabe_spitze"][achse] = True
    cells_b2 = plan.expand_all_cells(kampagne_b2)
    messung_b2 = [c for c in cells_b2 if c.posten == "messung" and c.backbone == backbone]
    assert len(messung_b2) == 3
    # Alle drei Seeds werden eigenstaendig offen (Seed bleibt im Alias-Schluessel).
    by_seed = {c.seed: c for c in messung_b2}
    for s_ in (1, 2, 3):
        assert not by_seed[s_].blockiert, f"{by_seed[s_].id}: sollte nach freigabe_spitze.{achse}=True offen sein."


# ============================================================================
# 4) --launch-args
# ============================================================================

def test_suche_alle_90_zellen_blockiert_ohne_budget_seen_images_final(cells_leer):
    """Without `budget_seen_images_final` all 90 suche cells are blocked, with a reason pointing to the warm-up."""
    suche_cells = [c for c in cells_leer if c.posten == "suche"]
    assert len(suche_cells) == A9_SOLL_JE_POSTEN["suche"]
    assert all(c.blockiert for c in suche_cells), (
        f"Offene suche-Zellen trotz fehlendem Budget: "
        f"{[c.id for c in suche_cells if not c.blockiert]}"
    )
    assert all("Vorlauf" in c.status for c in suche_cells), (
        f"Mindestens eine suche-Zelle ist blockiert, aber nicht mit Verweis auf den "
        f"Vorlauf: {[c.status for c in suche_cells if 'Vorlauf' not in c.status]}"
    )


def test_launch_args_suche_zelle_enthaelt_overlay_role_lr_seed_und_budget():
    """With a budget set, the cell opens and the value lands as `budget.seen_images=<value>` in the dotlist (a value differing from the defaults anchor)."""
    backbone = "dinov2_vitb14_generic"
    budget_wert = 1_000_000
    kampagne = copy.deepcopy(plan.load_kampagne())
    assert budget_wert != 2_560_000, "Testwert muss vom defaults.yaml-Anker abweichen."
    kampagne["ergebnisse"]["budget_seen_images_final"] = budget_wert

    cells = plan.expand_all_cells(kampagne)
    cell = next(
        c for c in cells if c.posten == "suche" and c.backbone == backbone
        and c.seed == 1 and c.lr == 1.0e-4
    )
    assert not cell.blockiert, f"Testzelle unerwartet blockiert: {cell.status}"
    assert cell.seen_images == budget_wert, "Kostenschaetzung uebernimmt den Override nicht."

    args = plan.build_launch_args(cell)
    tokens = __import__("shlex").split(args)

    assert f"backbone/{backbone}.yaml" in tokens
    assert "data.role=suche" in tokens
    assert "optim.lr=0.0001" in tokens
    assert "run.seed=1" in tokens
    assert f"budget.seen_images={budget_wert}" in tokens, (
        f"budget.seen_images={budget_wert} fehlt im Dotlist: {tokens}"
    )
    assert not any(t.startswith("run.zelle=") for t in tokens), (
        f"build_launch_args haengt run.zelle selbst an -- that is the launcher's job: {tokens}"
    )


def test_launch_args_gegenarm_zelle_overlay_reihenfolge_nach_backbone():
    """gegenarm_tokengitter.yaml must follow the backbone overlay in the token stream; aus_suche feeds optim.lr into the dotlist."""
    backbone = "dinov2_vitb14_generic"  # patch14, Klasse B (nicht gestuft)
    kampagne = copy.deepcopy(plan.load_kampagne())
    kampagne["ergebnisse"]["beste_lernrate"][backbone] = 1.0e-4
    cells = plan.expand_all_cells(kampagne)
    cell = next(c for c in cells if c.posten == "gegenarm" and c.backbone == backbone)
    assert not cell.blockiert, f"Testzelle unerwartet blockiert: {cell.status}"

    tokens = __import__("shlex").split(plan.build_launch_args(cell))
    backbone_overlay = f"backbone/{backbone}.yaml"
    assert backbone_overlay in tokens and "gegenarm_tokengitter.yaml" in tokens
    assert tokens.index(backbone_overlay) < tokens.index("gegenarm_tokengitter.yaml"), (
        f"gegenarm_tokengitter.yaml steht nicht NACH dem Backbone-Overlay: {tokens}"
    )
    assert "optim.lr=0.0001" in tokens, "aus_suche haette optim.lr aus beste_lernrate speisen muessen."


@pytest.mark.slow
@pytest.mark.parametrize(
    "backbone,sprosse,erwartetes_regime",
    [
        ("dinov2_vitb14_reg4_generic", "x15", "patch14_x15"),
        ("mae_vitb16", "nativ", "patch16_nativ"),
    ],
)
def test_launch_args_aufloesung_zelle_setzt_input_regime_je_patchgroesse(
    backbone: str, sprosse: str, erwartetes_regime: str
):
    """The aufloesung axis appends input.regime itself, derived from patch regime and rung: patch14 -> patch14_x15, patch16 -> patch16_nativ."""
    kampagne = copy.deepcopy(plan.load_kampagne())
    kampagne["ergebnisse"]["beste_lernrate"][backbone] = 1.0e-4
    cells = plan.expand_all_cells(kampagne)
    cell = next(
        c for c in cells
        if c.posten == "aufloesung" and c.backbone == backbone and c.sprosse == sprosse
    )
    assert not cell.blockiert, f"Testzelle unerwartet blockiert: {cell.status}"
    assert cell.regime == erwartetes_regime

    tokens = __import__("shlex").split(plan.build_launch_args(cell))
    assert f"input.regime={erwartetes_regime}" in tokens, tokens
    assert "data.role=suche" in tokens
    assert "optim.lr=0.0001" in tokens, "aus_suche haette optim.lr aus beste_lernrate speisen muessen."


def test_layer_zellen_tragen_companion_fold_feste_lr_backbone_taps_und_sind_offen(cells_basis):
    """Layer sweep cells: role companion, all 6 companion folds, fixed lr, `backbone.taps=[<N>]` in the dotlist, all 72 open (3 representatives x 4 taps x 6 folds)."""
    kampagne = plan.load_kampagne()
    layer_cells = [c for c in cells_basis if c.posten == "layer"]
    assert len(layer_cells) == 72

    companion_folds = set(kampagne["companion_folds"])
    assert {c.fold for c in layer_cells} == companion_folds
    assert {c.backbone for c in layer_cells} == set(
        kampagne["backbone_mengen"]["lernraten_vertreter"]
    )
    # Alle drei lernraten_vertreter sind ViT-B/12-Bloecke -> spread_taps(12) ==
    # [3,6,9,12] (DPT/DINOv2-Konvention, s. registry.py::spread_taps).
    assert {c.tap for c in layer_cells} == {3, 6, 9, 12}

    # ID-Reihenfolge ist seit der F.9-Revision Vertragsbestandteil (plan.py-Kommentar
    # "tap VOR fold ... jetzt Vertragsbestandteil") -- eine vertauschte Reihenfolge
    # (fold vor tap) waere sonst still durchgerutscht, weil die Mengen-Checks oben
    # dafuer blind sind.
    ids = {c.id for c in layer_cells}
    assert "layer/mae_vitb16/tap3/fold_v01/s1" in ids, sorted(ids)[:5]

    tap6_cell = next(c for c in layer_cells if c.tap == 6)
    assert not tap6_cell.blockiert, f"{tap6_cell.id}: sollte offen sein (O-28 entsperrt)."
    assert "backbone.taps=[6]" in tap6_cell.dotlist, tap6_cell.dotlist

    for c in layer_cells:
        assert not c.blockiert, (
            f"{c.id}: layer-Zellen sind seit O-28 (2026-09-11) nicht mehr pauschal "
            f"blockiert: {c.status!r}"
        )
        assert f"backbone.taps=[{c.tap}]" in c.dotlist, (
            f"{c.id}: dotlist trägt nicht den zu diesem Tap passenden Override: {c.dotlist!r}"
        )
        assert "data.role=companion" in c.dotlist
        assert f"data.fold={c.fold}" in c.dotlist, (
            f"{c.id}: dotlist trägt einen anderen Fold als c.fold: {c.dotlist!r}"
        )
        assert "optim.lr=0.0001" in c.dotlist, (
            f"{c.id}: layer.lr.modus=fest (1e-4) -- KEIN aus_suche, unabhaengig von "
            f"ergebnisse.beste_lernrate."
        )


@pytest.mark.slow
def test_layer_zellen_bleiben_offen_unabhaengig_von_beste_lernrate():
    """layer.lr.modus=fest ignores `beste_lernrate`: all 72 cells stay open and keep optim.lr=0.0001."""
    kampagne = copy.deepcopy(plan.load_kampagne())
    fremder_wert = 9.99e-2  # klar unterscheidbar von 1e-4 -- ein Treffer waere kein Zufall
    for bb in kampagne["backbone_mengen"]["lernraten_vertreter"]:
        kampagne["ergebnisse"]["beste_lernrate"][bb] = fremder_wert
    cells = plan.expand_all_cells(kampagne)
    layer_cells = [c for c in cells if c.posten == "layer"]
    assert len(layer_cells) == 72
    assert all(not c.blockiert for c in layer_cells), (
        f"Zellen unerwartet blockiert: {[c.id for c in layer_cells if c.blockiert]}"
    )
    assert all("optim.lr=0.0001" in c.dotlist for c in layer_cells), (
        f"beste_lernrate={fremder_wert} ist in mindestens einer layer-Zelle durchgesickert: "
        f"{[c.id for c in layer_cells if 'optim.lr=0.0001' not in c.dotlist]}"
    )


def test_launch_args_blockierte_zelle_liefert_exit_ungleich_null(capsys, cells_basis):
    """main() exits non-zero for a blocked cell and names 'blockiert' in the error text, not just 'not found'."""
    # Non-top backbones carry a best learning rate; the staged top cell (ViT-g) stays blocked
    # because ergebnisse.freigabe_spitze is null.
    zelle_id = "messung/dinov2_vitg14_reg4_generic/s1"
    cell = next(c for c in cells_basis if c.id == zelle_id)
    assert cell.blockiert, f"Testannahme verletzt: {zelle_id} ist nicht blockiert."

    rc = plan.main(["--zelle", zelle_id, "--launch-args"])
    captured = capsys.readouterr()

    assert rc != 0
    assert "blockiert" in captured.err, captured.err


# ============================================================================
# 3b) Vorlauf-Spitze + Gegenarm-Ausnahme + Aliasse
# ============================================================================

@pytest.mark.slow
def test_vorlauf_offen_auch_fuer_spitze_andere_posten_blockiert(kampagne_leer):
    """All warm-up cells (incl. g, H+) are open; top-class cells of postens with a release requirement stay blocked."""
    # The warm-up has `freigabe_erforderlich: false`: its top-class cells run without the release.
    cells = plan.expand_all_cells(copy.deepcopy(kampagne_leer))
    vorlauf_cells = [c for c in cells if c.posten == "vorlauf"]
    assert len(vorlauf_cells) == A9_SOLL_JE_POSTEN["vorlauf"]
    assert all(not c.blockiert for c in vorlauf_cells), [c.id for c in vorlauf_cells if c.blockiert]

    # Postens with a release requirement stay closed for the top backbones while `freigabe_spitze` is not True.
    spitze = {"dinov2_vitg14_reg4_generic", "dinov3_vith16plus_generic"}
    for c in cells:
        if c.posten in {"suche", "messung", "begleiter"} and c.backbone in spitze:
            assert c.blockiert, c.id
            if c.posten != "suche":  # suche is first held by the budget gate
                assert "staged release" in c.status, f"{c.id}: {c.status!r}"


@pytest.mark.slow
def test_gegenarm_ignoriert_spitzen_gate_vitg_oeffnet_mit_beste_lernrate():
    """gegenarm sets spitze_ungebunden: the ViT-g counter-arm opens with only `beste_lernrate` set, without `freigabe_spitze`."""
    backbone = "dinov2_vitg14_reg4_generic"
    # Use a copy with emptied release and without a learning rate for this backbone, so the test
    # does not depend on the live campaign state.
    kampagne_orig = copy.deepcopy(plan.load_kampagne())
    kampagne_orig["ergebnisse"]["freigabe_spitze"] = {k: None for k in kampagne_orig["ergebnisse"]["freigabe_spitze"]}
    kampagne_orig["ergebnisse"]["beste_lernrate"].pop(backbone, None)

    # Gegenprobe zuerst: ohne beste_lernrate ist die Zelle blockiert, aber NICHT wegen
    # der Spitze -- das Gate ist wirklich aus, nicht nur zufaellig durch eine andere
    # Bedingung verdeckt.
    cell_vorher = next(
        c for c in plan.expand_all_cells(kampagne_orig) if c.posten == "gegenarm" and c.backbone == backbone
    )
    assert cell_vorher.blockiert
    assert "Spitze" not in cell_vorher.status, (
        f"gegenarm/{backbone} blockiert trotz spitze_ungebunden mit Spitzen-Grund: "
        f"{cell_vorher.status!r}"
    )
    assert "beste Lernrate" in cell_vorher.status, cell_vorher.status

    kampagne = copy.deepcopy(kampagne_orig)
    kampagne["ergebnisse"]["beste_lernrate"][backbone] = 1.0e-4
    cells = plan.expand_all_cells(kampagne)
    cell = next(c for c in cells if c.posten == "gegenarm" and c.backbone == backbone)
    assert not cell.blockiert, f"{cell.id}: sollte trotz ungesetzter freigabe_spitze offen sein: {cell.status!r}"


def test_alias_genau_drei_vorlauf_lr_zellen_zeigen_auf_vorlauf(cells_basis):
    """Exactly three vorlauf_lr cells (lr 1e-4) alias the warm-up cell of the same backbone; only the 'alias: vorlauf/' prefix is counted."""
    kampagne = plan.load_kampagne()
    vertreter = kampagne["backbone_mengen"]["lernraten_vertreter"]

    vorlauf_aliase = [c for c in cells_basis if c.status.startswith("alias: vorlauf/")]
    assert len(vorlauf_aliase) == 3, [c.id for c in vorlauf_aliase]

    erwartete_ids = {f"vorlauf_lr/{bb}/lr1e-4/s1" for bb in vertreter}
    assert {c.id for c in vorlauf_aliase} == erwartete_ids

    for c in vorlauf_aliase:
        assert c.status == f"alias: vorlauf/{c.backbone}/s1", (
            f"{c.id}: zeigt auf das falsche Ziel: {c.status!r}"
        )

    # Exactly three aliases in the whole plan: the 1e-4 cells of the learning-rate axis.
    # Seeds are part of the alias key and do not collapse.
    alle_aliase = [c for c in cells_basis if c.status.startswith("alias: ")]
    assert len(alle_aliase) == 3, [f"{c.id} -> {c.status}" for c in alle_aliase]


# 6) Schema/Defaults-Spiegel fuer run.zelle
# ============================================================================
#
# Bereits generisch abgedeckt durch
# tests/test_config_mirror.py::test_defaults_schema_key_sets_match (flache
# dotted-Key-Menge defaults.yaml == schema.yaml, run.zelle eingeschlossen).
# Hier nur eine schnelle, unabhaengige Existenzpruefung -- keine Duplikat-Logik.

def test_run_zelle_key_existiert_in_defaults_und_schema():
    from frozen_backbones.config import defaults_schema_mirror

    module_dir = Path(__file__).resolve().parent.parent
    defaults_path = module_dir / "conf" / "defaults.yaml"
    schema_path = module_dir / "conf" / "schema.yaml"

    defaults_keys, schema_keys = defaults_schema_mirror(defaults_path, schema_path)
    assert "run.zelle" in defaults_keys
    assert "run.zelle" in schema_keys
