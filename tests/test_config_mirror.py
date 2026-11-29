"""Config mirror test: flat key set of defaults equals schema, overlays are subsets of defaults, hard validation passes, freeze and write-once hold."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml
from omegaconf import OmegaConf
from omegaconf.errors import ReadonlyConfigError

from frozen_backbones.config import (
    ConfigLoadError,
    defaults_schema_mirror,
    flatten_leaf_keys,
    load_config,
    load_overlay_raw,
)
from frozen_backbones.fm.registry import REGISTRY


# Bewusst lokal berechnet statt aus conftest importiert — unabhängig von
# pytests sys.path-Insertion-Reihenfolge (kein __init__.py in tests/).
_MODULE_DIR = Path(__file__).resolve().parent.parent
_CONF_DIR = _MODULE_DIR / "conf"
DEFAULTS_PATH = _CONF_DIR / "defaults.yaml"
SCHEMA_PATH = _CONF_DIR / "schema.yaml"
OVERLAY_ROOT = _CONF_DIR / "overlays"

_ALL_OVERLAYS = sorted(OVERLAY_ROOT.rglob("*.yaml"))


# ============================================================================
# Bildgrößen-Achse: input.regime-Enum <->
# input.resolution-Schlüsselmenge. test_defaults_schema_key_sets_match oben
# deckt bereits ab, DASS jeder input.resolution.<regime>-Schlüssel auf beiden
# Seiten (defaults.yaml/schema.yaml) als dotted Blatt-Key existiert — NICHT,
# dass die WERTE des `input.regime`-Enums selbst mit dieser Schlüsselmenge
# übereinstimmen. Eine Drift dort (z.B. ein Regime unter input.resolution ohne
# passenden Enum-Wert, oder umgekehrt) würde erst als Yamale-Ablehnung in einem
# GPU-Lauf auffallen, nicht im CPU-Spiegeltest oben — deshalb hier separat.
# ============================================================================

_ENUM_RE = re.compile(r"enum\(([^)]*)\)")


def _extract_enum_values(raw_field: str) -> set[str]:
    """String values of a Yamale `enum(...)` field string, via a small regex."""
    match = _ENUM_RE.search(raw_field)
    if not match:
        raise ValueError(f"Kein enum(...) in {raw_field!r} gefunden.")
    values: set[str] = set()
    for token in match.group(1).split(","):
        token = token.strip()
        if token.startswith("'") and token.endswith("'"):
            values.add(token[1:-1])
    return values


def _load_schema_named_fields(schema_path: Path) -> dict:
    """All named Yamale documents (multi-document YAML) as {name: fields}."""
    with open(schema_path, encoding="utf-8") as f:
        docs = [d for d in yaml.safe_load_all(f) if d]
    named: dict = {}
    for doc in docs[1:]:
        for name, fields in doc.items():
            named[name] = fields
    return named


def test_extract_enum_values_discriminates_missing_entry():
    """The extractor must expose a missing enum entry as a set difference; otherwise the enum test below would pass vacuously."""
    vollstaendig = "enum( 'patch16', 'patch14_bild', 'patch16_x15', required=False)"
    unvollstaendig = "enum( 'patch16', 'patch14_bild', required=False)"

    werte_vollstaendig = _extract_enum_values(vollstaendig)
    werte_unvollstaendig = _extract_enum_values(unvollstaendig)

    assert werte_vollstaendig == {"patch16", "patch14_bild", "patch16_x15"}
    assert werte_unvollstaendig == {"patch16", "patch14_bild"}
    assert werte_vollstaendig != werte_unvollstaendig
    assert werte_vollstaendig - werte_unvollstaendig == {"patch16_x15"}


def test_input_regime_enum_matches_resolution_keys():
    """schema.yaml input regime enum equals the keys of defaults.yaml input.resolution, including the B.4 regimes."""
    named = _load_schema_named_fields(SCHEMA_PATH)
    regime_field = named["input_schema"]["regime"]
    schema_regimes = _extract_enum_values(regime_field)

    defaults_cfg = OmegaConf.load(DEFAULTS_PATH)
    resolution_keys = set(
        OmegaConf.to_container(defaults_cfg.input.resolution, resolve=False).keys()
    )

    assert schema_regimes == resolution_keys, (
        f"schema.yaml input_schema.regime={sorted(schema_regimes)} != "
        f"defaults.yaml input.resolution-Schluessel={sorted(resolution_keys)}"
    )
    assert schema_regimes == {
        "patch16", "patch14_bild", "patch14_tokengitter",
        "patch16_x15", "patch14_x15", "patch16_nativ", "patch14_nativ",
    }


_ALL_REGIMES = sorted(
    OmegaConf.to_container(OmegaConf.load(DEFAULTS_PATH).input.resolution, resolve=False).keys()
)


@pytest.mark.parametrize("regime", _ALL_REGIMES)
def test_load_config_accepts_every_input_regime_and_resolves_its_resolution(regime: str):
    """`--set input.regime=<r>` for each of the 7 regimes passes load_config() and resolves to the [H,W] pair in defaults.yaml."""
    cfg, _, _ = load_config([], dotlist=[f"input.regime={regime}"], persist=False)
    assert cfg.input.regime == regime

    expected_hw = tuple(OmegaConf.load(DEFAULTS_PATH).input.resolution[regime])
    assert tuple(cfg.input.resolution[regime]) == expected_hw


def test_load_config_rejects_unknown_input_regime():
    """Negative counterpart: an unknown regime is rejected, so a catch-all enum would not pass unnoticed."""
    with pytest.raises(ConfigLoadError):
        load_config([], dotlist=["input.regime=patch12_phantasie"], persist=False)


_OFFENER_BLATT_RE = re.compile(r"^\s*(map|list)\(")
_INCLUDE_RE_TEST = re.compile(r"^include\(\s*'([^']+)'")


def _schema_offene_blaetter(schema_path: Path) -> set[str]:
    """Dotted paths of schema entries of type `map(...)` or `list(...)`; each counts as one leaf."""
    with open(schema_path, encoding="utf-8") as f:
        docs = [d for d in yaml.safe_load_all(f) if d]
    named: dict = {}
    for doc in docs[1:]:
        named.update(doc)

    def gehe(fields: dict, prefix: str) -> set[str]:
        out: set[str] = set()
        for key, raw in fields.items():
            dotted = f"{prefix}{key}"
            if isinstance(raw, str):
                inc = _INCLUDE_RE_TEST.match(raw.strip())
                if inc:
                    out |= gehe(named[inc.group(1)], f"{dotted}.")
                elif _OFFENER_BLATT_RE.match(raw):
                    out.add(dotted)
        return out

    return gehe(docs[0], "")


def _auf_offene_blaetter_falten(defaults_keys: set[str], offene: set[str]) -> set[str]:
    """Fold every defaults key below an open leaf (map/list) into that leaf."""
    gefaltet: set[str] = set()
    for k in defaults_keys:
        teile = k.split(".")
        for n in range(1, len(teile) + 1):
            if ".".join(teile[:n]) in offene:
                gefaltet.add(".".join(teile[:n]))
                break
        else:
            gefaltet.add(k)
    return gefaltet


def _spiegel_differenz(defaults_path: Path, schema_path: Path) -> tuple[set[str], set[str]]:
    """(in defaults only, in schema only), with map/list treated as leaves."""
    defaults_keys, schema_keys = defaults_schema_mirror(defaults_path, schema_path)
    d = _auf_offene_blaetter_falten(defaults_keys, _schema_offene_blaetter(schema_path))
    return d - schema_keys, schema_keys - d


def test_defaults_schema_key_sets_match():
    """The flat dotted key sets of defaults.yaml and schema.yaml are identical, with include() indirection resolved and map/list entries as leaves."""
    defaults_keys, schema_keys = defaults_schema_mirror(DEFAULTS_PATH, SCHEMA_PATH)
    missing_in_schema, missing_in_defaults = _spiegel_differenz(DEFAULTS_PATH, SCHEMA_PATH)

    assert not missing_in_schema, f"In defaults.yaml, fehlt in schema.yaml: {sorted(missing_in_schema)}"
    assert not missing_in_defaults, f"In schema.yaml, fehlt in defaults.yaml: {sorted(missing_in_defaults)}"
    assert len(defaults_keys) > 0
    # die gefalteten Blaetter existieren wirklich (sonst waere die Faltung ein No-op)
    offene = _schema_offene_blaetter(SCHEMA_PATH)
    assert {"augment.color_jitter", "input.grid", "data.evaluated_classes"} <= offene
    # the folding itself is not a no-op (synthetic input, since no map leaf with nested defaults remains)
    assert _auf_offene_blaetter_falten({"a.b", "a.c", "d"}, {"a"}) == {"a", "d"}


def _mini_schema(tmp_path: Path, defaults_text: str, schema_text: str) -> tuple[Path, Path]:
    d, s = tmp_path / "defaults.yaml", tmp_path / "schema.yaml"
    d.write_text(defaults_text, encoding="utf-8")
    s.write_text(schema_text, encoding="utf-8")
    return d, s


_MINI_SCHEMA = (
    "a: include('a_schema')\nb: int()\n---\na_schema:\n  farben: map(str(), required=False)\n"
    "  reihe: list(str(), required=False)\n  n: int()\n"
)


def test_spiegel_map_und_list_sind_blaetter(tmp_path):
    """Positive: sub-keys below map(...) and entries below list(...) are not required individually."""
    d, s = _mini_schema(tmp_path, "a:\n  farben: {rot: x, gruen: y}\n  reihe: [p, q]\n  n: 1\nb: 2\n", _MINI_SCHEMA)
    assert _spiegel_differenz(d, s) == (set(), set())
    # und die rohe Zaehlung aus frozen_backbones.config sieht den Unterschied (Beleg, dass die Faltung etwas tut)
    roh_d, roh_s = defaults_schema_mirror(d, s)
    assert roh_d - roh_s == {"a.farben.rot", "a.farben.gruen"}


def test_spiegel_erkennt_echten_fehlenden_schluessel(tmp_path):
    """Negative: a truly missing key is still reported on both sides."""
    # (1) defaults kennt einen Schluessel, den das Schema nicht fuehrt; daneben ein map-Unterschluessel (darf nicht stoeren)
    d, s = _mini_schema(tmp_path, "a:\n  farben: {rot: x}\n  reihe: [p]\n  n: 1\n  neu: 3\nb: 2\n", _MINI_SCHEMA)
    assert _spiegel_differenz(d, s) == ({"a.neu"}, set())
    # (2) Schema fuehrt einen Schluessel, den defaults nicht hat
    d, s = _mini_schema(tmp_path, "a:\n  farben: {rot: x}\n  reihe: [p]\n  n: 1\n", _MINI_SCHEMA)
    assert _spiegel_differenz(d, s) == (set(), {"b"})
    # (3) Unterschluessel unter einem SKALAR-Eintrag (int) werden NICHT als map behandelt
    d, s = _mini_schema(tmp_path, "a:\n  farben: {rot: x}\n  reihe: [p]\n  n: {x: 1}\nb: 2\n", _MINI_SCHEMA)
    assert _spiegel_differenz(d, s) == ({"a.n.x"}, {"a.n"})
    # (4) fehlt das map-Blatt in defaults ganz, meldet das Schema-Seite es
    d, s = _mini_schema(tmp_path, "a:\n  reihe: [p]\n  n: 1\nb: 2\n", _MINI_SCHEMA)
    assert _spiegel_differenz(d, s) == (set(), {"a.farben"})


@pytest.mark.parametrize(
    "overlay_path",
    _ALL_OVERLAYS,
    ids=[str(p.relative_to(OVERLAY_ROOT)) for p in _ALL_OVERLAYS],
)
def test_overlay_keys_are_subset_of_defaults(overlay_path: Path):
    defaults_keys, _ = defaults_schema_mirror(DEFAULTS_PATH, SCHEMA_PATH)

    overlay_cfg = load_overlay_raw(overlay_path, overlay_root=OVERLAY_ROOT)
    overlay_keys = flatten_leaf_keys(OmegaConf.to_container(overlay_cfg, resolve=False))

    extra = overlay_keys - defaults_keys
    assert not extra, f"{overlay_path}: Keys ausserhalb von defaults.yaml: {sorted(extra)}"


_BACKBONE_OVERLAYS = sorted((OVERLAY_ROOT / "backbone").glob("*.yaml"))


@pytest.mark.parametrize(
    "overlay_path", _BACKBONE_OVERLAYS, ids=[p.stem for p in _BACKBONE_OVERLAYS]
)
def test_backbone_overlay_resolves_default_regime_by_patch_regime(overlay_path: Path):
    """Each of the 18 backbone overlays resolves, without further overlays, to the default regime of its patch regime (patch14 -> patch14_bild, patch16 -> patch16)."""
    key = overlay_path.stem
    assert key in REGISTRY, f"{overlay_path}: Overlay-Name {key!r} ist kein REGISTRY-Schluessel."
    spec = REGISTRY[key]
    expected_regime = "patch14_bild" if spec.patch_regime == "patch14" else "patch16"

    cfg, _, _ = load_config([f"backbone/{key}"], persist=False)
    assert cfg.backbone.key == key
    assert cfg.input.regime == expected_regime, (
        f"{overlay_path}: input.regime={cfg.input.regime!r}, erwartet {expected_regime!r} "
        f"fuer spec.patch_regime={spec.patch_regime!r}."
    )


@pytest.mark.parametrize(
    "patch14_key", [k for k, s in REGISTRY.items() if s.patch_regime == "patch14"]
)
def test_gegenarm_tokengitter_overlay_order_contract(patch14_key: str):
    """`gegenarm_tokengitter.yaml` sets only input.regime and must come after the backbone overlay, or the backbone default wins again."""
    correct_order, _, _ = load_config(
        [f"backbone/{patch14_key}", "gegenarm_tokengitter"], persist=False
    )
    assert correct_order.input.regime == "patch14_tokengitter"

    reversed_order, _, _ = load_config(
        ["gegenarm_tokengitter", f"backbone/{patch14_key}"], persist=False
    )
    assert reversed_order.input.regime == "patch14_bild", (
        f"[{patch14_key}] umgekehrte Reihenfolge lieferte "
        f"{reversed_order.input.regime!r} — Merge-Reihenfolge-Kontrakt hat sich "
        f"veraendert, gegenarm_tokengitter-Kopf pruefen."
    )


def test_at_least_18_backbone_overlays_and_2_vorlauf_overlays_exist():
    backbone_overlays = sorted((OVERLAY_ROOT / "backbone").glob("*.yaml"))
    assert len(backbone_overlays) == 18, [p.name for p in backbone_overlays]

    vorlauf_overlays = {p.name for p in OVERLAY_ROOT.glob("vorlauf_*.yaml")}
    assert vorlauf_overlays == {"vorlauf_budget.yaml", "vorlauf_lr.yaml"}


def test_load_config_hard_mode_passes_with_no_overlays():
    cfg, run_id, run_dir = load_config([], persist=False)

    assert OmegaConf.is_readonly(cfg)
    assert OmegaConf.is_struct(cfg)
    assert cfg.run.name == "baseline"
    assert run_id.endswith("_baseline")
    assert run_dir is None


def test_load_config_with_backbone_and_vorlauf_overlays():
    cfg, _, _ = load_config(
        ["vorlauf_budget.yaml", "backbone/dinov2_vitb14_generic.yaml"],
        persist=False,
    )
    assert cfg.data.role == "vorlauf"
    assert cfg.budget.seen_images == 10240000
    assert cfg.backbone.key == "dinov2_vitb14_generic"
    # input.regime is three-valued; "patch14" is only spec.patch_regime (registry.py, separate
    # namespace). The default for patch-14 backbones is "patch14_bild" (defaults.yaml input.regime).
    assert cfg.input.regime == "patch14_bild"


def test_load_config_rejects_unknown_key():
    with pytest.raises(ConfigLoadError):
        load_config([], dotlist=["nicht_existierender_key.wert=1"], persist=False)


def test_load_config_rejects_out_of_range_value():
    with pytest.raises(ConfigLoadError):
        load_config([], dotlist=["augment.hflip_p=1.5"], persist=False)


def test_frozen_config_rejects_assignment():
    cfg, _, _ = load_config([], persist=False)
    with pytest.raises(ReadonlyConfigError):
        cfg.run.seed = 999


def test_write_once_guard_allows_identical_resume(tmp_path):
    run_dir = tmp_path / "run_a"
    cfg1, run_id1, dir1 = load_config([], dotlist=["run.seed=1"], run_base_dir=str(run_dir), persist=True)
    cfg2, run_id2, dir2 = load_config([], dotlist=["run.seed=1"], run_base_dir=str(run_dir), persist=True)
    assert dir1 == dir2
    assert (dir1 / "resolved_config.yaml").is_file()


def test_write_once_guard_detects_divergent_config(tmp_path):
    run_dir = tmp_path / "run_b"
    load_config([], dotlist=["run.seed=1"], run_base_dir=str(run_dir), persist=True)
    with pytest.raises(ConfigLoadError):
        load_config([], dotlist=["run.seed=2"], run_base_dir=str(run_dir), persist=True)
