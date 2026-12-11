"""Campaign book: expands `conf/kampagne.yaml` into single run cells.

One cell = one training run (posten x backbone x [learning rate | fold | tap] x seed). Cell ids are stable, e.g.
`suche/dinov2_vitb14_reg4_generic/lr3.16e-4/s1`.

CLI (`python -m frozen_backbones.kampagne.plan ...`):
    --check                 cell count per posten (target from kampagne.yaml vs. actual), open and blocked cells
    --zelle <id>            one cell; with --launch-args as overlay/--set arguments for the launcher (without
                            `run.zelle=<id>`, which the launcher appends; for `lr.modus: parameter` the line
                            `# set optim.lr` goes to stderr, since the cell carries no learning rate), with --json as JSON
    --json                  all cells as a JSON list
    --zellen <posten>       cell ids of this posten, one per line

There is no Yamale schema for kampagne.yaml; `KampagneError` aborts loudly on a missing required field or if the
backbone set differs from `fm.registry.REGISTRY`.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import shlex
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from frozen_backbones.fm import registry as fm_registry


_CODE_DIR = Path(__file__).resolve().parent          # src/frozen_backbones/kampagne
_MODULE_DIR = _CODE_DIR.parent.parent.parent          # -> src/frozen_backbones -> src -> repository root
_CONF_DIR = _MODULE_DIR / "conf"
_KAMPAGNE_PATH = _CONF_DIR / "kampagne.yaml"
_OVERLAY_ROOT = _CONF_DIR / "overlays"
_DEFAULTS_PATH = _CONF_DIR / "defaults.yaml"

# Only grid runs show the learning rate in the cell id (fest/parameter carry no per-cell value).
_LR_MODI_MIT_ID = {"gitter"}


class KampagneError(Exception):
    """Error while loading or expanding conf/kampagne.yaml."""


@dataclass(frozen=True)
class Cell:
    id: str
    posten: str
    backbone: str
    groessenklasse: str
    regime: str
    overlays: list[str]
    dotlist: list[str]
    seen_images: int
    status: str                     # "offen" | "alias: <id>"
    seed: int
    lr: float | None = None
    fold: str | None = None
    tap: int | None = None

    @property
    def blockiert(self) -> bool:
        return self.status != "offen"



def _fmt_lr(value: float) -> str:
    """Canonical short form for cell ids: 1e-05 -> '1e-5', 0.000316 -> '3.16e-4'.

    Always goes through the exponent form, since the 'g' format would give '0.0001' for 1e-4."""
    s = f"{value:.3e}"
    mantissa, exp = s.split("e")
    if "." in mantissa:
        mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exp)}"


def _raw_yaml(path: Path) -> dict:
    if not path.exists():
        raise KampagneError(f"File not found: {path}")
    raw = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    return raw or {}


def load_kampagne(path: Path = _KAMPAGNE_PATH) -> dict:
    return _raw_yaml(path)


def _require(d: dict, key: str, context: str) -> Any:
    if key not in d:
        raise KampagneError(f"{context}: required field '{key}' is missing.")
    return d[key]


def _defaults_seen_images() -> int:
    raw = _raw_yaml(_DEFAULTS_PATH)
    try:
        return int(raw["budget"]["seen_images"])
    except (KeyError, TypeError) as exc:
        raise KampagneError(f"defaults.yaml: budget.seen_images not readable ({exc}).") from exc


def _overlay_name_for_backbone(bb: str) -> str:
    return f"backbone/{bb}.yaml"


def _resolve_overlay_names(overlay_templates: list[str], bb: str) -> list[str]:
    return [
        _overlay_name_for_backbone(bb) if ov == "{backbone}" else ov
        for ov in overlay_templates
    ]


def _size_class_map(kampagne: dict) -> dict[str, str]:
    """backbone_key -> size class; checks that the set equals fm.registry.REGISTRY."""
    klassen = _require(kampagne, "groessenklassen", "kampagne.yaml")
    mapping: dict[str, str] = {}
    for klasse, spec in klassen.items():
        for bb in _require(spec, "backbones", f"groessenklassen.{klasse}"):
            if bb in mapping:
                raise KampagneError(
                    f"Backbone {bb!r} is in more than one size class ({mapping[bb]!r} and {klasse!r})."
                )
            mapping[bb] = klasse

    registry_keys = set(fm_registry.REGISTRY.keys())
    kampagne_keys = set(mapping.keys())
    if registry_keys != kampagne_keys:
        raise KampagneError(
            "kampagne.yaml::groessenklassen does not cover the same backbone set as "
            f"fm.registry.REGISTRY. Only in registry: {sorted(registry_keys - kampagne_keys)}; "
            f"only in kampagne.yaml: {sorted(kampagne_keys - registry_keys)}."
        )
    return mapping


def _backbone_set(kampagne: dict, mengen_key: str) -> list[str]:
    if mengen_key == "alle":
        return sorted(fm_registry.REGISTRY.keys())
    vertreter = (kampagne.get("backbone_mengen") or {}).get(mengen_key)
    if not isinstance(vertreter, list) or not vertreter:
        raise KampagneError(
            f"posten.backbones={mengen_key!r} is neither 'alle' nor a non-empty list under "
            f"backbone_mengen.{mengen_key} in kampagne.yaml."
        )
    unknown = set(vertreter) - set(fm_registry.REGISTRY.keys())
    if unknown:
        raise KampagneError(f"backbone_mengen.{mengen_key}: unknown backbones {sorted(unknown)}")
    return list(vertreter)


def _backbone_taps(bb: str) -> list[int]:
    """1-indexed tap numbers (fm.registry.spread_taps) for this backbone."""
    spec = fm_registry.REGISTRY[bb]
    depth = int(spec.tap_modules[-1].split(".")[1]) + 1
    return fm_registry.spread_taps(depth)


def _effective_regime_and_seen_images(overlay_names: list[str], defaults_seen_images: int) -> tuple[str, int]:
    """Read input.regime and budget.seen_images from the cell's overlay files (later overlays win, as in load_config).

    The budget is `budget.seen_images` of conf/defaults.yaml unless an overlay sets it."""
    regime: str | None = None
    seen_images = defaults_seen_images
    for name in overlay_names:
        raw = _raw_yaml(_OVERLAY_ROOT / name)
        r = (raw.get("input") or {}).get("regime")
        if r is not None:
            regime = r
        si = (raw.get("budget") or {}).get("seen_images")
        if si is not None:
            seen_images = int(si)
    if regime is None:
        raise KampagneError(
            f"No overlay in {overlay_names} sets input.regime; backbone overlay missing?"
        )
    return regime, seen_images


def expand_posten(kampagne: dict, posten: dict, size_class: dict[str, str]) -> list[Cell]:
    posten_id = _require(posten, "id", "posten-Eintrag")
    context = f"posten.{posten_id}"
    rolle = _require(posten, "rolle", context)
    backbones = _backbone_set(kampagne, _require(posten, "backbones", context))
    overlay_templates = _require(posten, "overlays", context)
    seeds = _require(posten, "seeds", context)
    lr_spec = _require(posten, "lr", context)
    lr_modus = _require(lr_spec, "modus", f"{context}.lr")
    defaults_seen_images = _defaults_seen_images()

    folds: list[str | None]
    if posten.get("folds") == "companion_folds":
        folds = list(_require(kampagne, "companion_folds", "kampagne.yaml"))
    else:
        folds = [None]

    tap_axis = posten.get("taps") == "registry_spread"

    cells: list[Cell] = []
    for bb in backbones:
        if bb not in size_class:
            raise KampagneError(f"{context}: backbone {bb!r} has no size class.")
        klasse = size_class[bb]
        overlay_names = _resolve_overlay_names(overlay_templates, bb)
        regime, seen_images = _effective_regime_and_seen_images(overlay_names, defaults_seen_images)

        if lr_modus == "gitter":
            lr_werte: list[float | None] = list(_require(kampagne, "lernraten_gitter", "kampagne.yaml"))
        elif lr_modus == "fest":
            lr_werte = [float(_require(lr_spec, "wert", f"{context}.lr"))]
        elif lr_modus == "parameter":
            lr_werte = [None]
        else:
            raise KampagneError(f"{context}: unknown lr.modus={lr_modus!r}")

        taps: list[int | None] = _backbone_taps(bb) if tap_axis else [None]

        for lr in lr_werte:
            for fold in folds:
                for tap in taps:
                    for seed in seeds:
                        dotlist = [f"data.role={rolle}"]
                        if fold is not None:
                            dotlist.append(f"data.fold={fold}")
                        if lr is not None:
                            dotlist.append(f"optim.lr={lr}")
                        if tap is not None:
                            # Single-tap override: [<N>] is padded to four levels (see resolve_taps_override).
                            dotlist.append(f"backbone.taps=[{tap}]")
                        dotlist.append(f"run.seed={seed}")

                        id_parts = [posten_id, bb]
                        if lr_modus in _LR_MODI_MIT_ID and lr is not None:
                            id_parts.append(f"lr{_fmt_lr(lr)}")
                        # tap before fold ('layer/<key>/tap<N>/<fold>/s1'); the order is part of the cell id contract.
                        if tap is not None:
                            id_parts.append(f"tap{tap}")
                        if fold is not None:
                            id_parts.append(fold)
                        id_parts.append(f"s{seed}")

                        cells.append(
                            Cell(
                                id="/".join(id_parts),
                                posten=posten_id,
                                backbone=bb,
                                groessenklasse=klasse,
                                regime=regime,
                                overlays=overlay_names,
                                dotlist=dotlist,
                                seen_images=seen_images,
                                status="offen",
                                seed=seed,
                                lr=lr,
                                fold=fold,
                                tap=tap,
                            )
                        )
    return cells


def expand_all_cells(kampagne: dict | None = None) -> list[Cell]:
    kampagne = kampagne if kampagne is not None else load_kampagne()
    size_class = _size_class_map(kampagne)
    posten_liste = _require(kampagne, "posten", "kampagne.yaml")
    cells: list[Cell] = []
    for posten in posten_liste:
        cells.extend(expand_posten(kampagne, posten, size_class))
    return _mark_aliases(cells)


def _mark_aliases(cells: list[Cell]) -> list[Cell]:
    """Cells with an identical start specification (overlays + dotlist) are ONE run.

    The later cell is marked `alias: <id>`: it still counts toward its posten but is never started, and the status
    code takes the state of the target cell."""
    # Compare the resolved config (minus `run`), not the raw spec: one configuration can be written two ways.
    from frozen_backbones.config import load_config

    seen: dict[str, str] = {}
    out: list[Cell] = []
    for c in cells:
        if c.blockiert:
            out.append(c)
            continue
        cfg, _, _ = load_config(overlays=list(c.overlays), dotlist=list(c.dotlist), persist=False)
        merged = OmegaConf.to_container(cfg, resolve=True)
        # Only the seed of `run` stays in the key (it is part of the start spec, so s2/s3 are no aliases of s1).
        merged["run"] = {"seed": (merged.get("run") or {}).get("seed")}
        key = json.dumps(merged, sort_keys=True, default=str)
        if key in seen:
            out.append(dataclasses.replace(c, status=f"alias: {seen[key]}"))
            continue
        seen[key] = c.id
        out.append(c)
    return out



def build_check_report(kampagne: dict, cells: list[Cell]) -> dict:
    posten_liste = _require(kampagne, "posten", "kampagne.yaml")
    by_posten: dict[str, list[Cell]] = {}
    for c in cells:
        by_posten.setdefault(c.posten, []).append(c)

    zeilen = []
    ist_gesamt = 0
    soll_gesamt = 0
    abweichung = False
    for posten in posten_liste:
        pid = posten["id"]
        soll = int(posten.get("soll", -1))
        ist = len(by_posten.get(pid, []))
        blockiert = sum(1 for c in by_posten.get(pid, []) if c.blockiert)
        if soll != ist:
            abweichung = True
        zeilen.append(
            {
                "posten": pid,
                "soll": soll,
                "ist": ist,
                "blockiert": blockiert,
                "offen": ist - blockiert,
            }
        )
        ist_gesamt += ist
        soll_gesamt += soll

    soll_dokument = int(kampagne.get("soll_gesamt", -1))
    if soll_dokument != soll_gesamt:
        abweichung = True

    return {
        "posten": zeilen,
        "soll_gesamt": soll_gesamt,
        "ist_gesamt": ist_gesamt,
        "soll_gesamt_dokument": soll_dokument,
        "abweichung": abweichung,
    }


def print_check_report(report: dict) -> None:
    print(f"{'Posten':<12} {'Soll':>6} {'Ist':>6} {'offen':>6} {'blockiert':>10}")
    for row in report["posten"]:
        flag = " <-- MISMATCH" if row["soll"] != row["ist"] else ""
        print(
            f"{row['posten']:<12} {row['soll']:>6} {row['ist']:>6} {row['offen']:>6} "
            f"{row['blockiert']:>10}{flag}"
        )
    print("-" * 46)
    flag = " <-- MISMATCH" if report["soll_gesamt"] != report["ist_gesamt"] else ""
    print(
        f"{'Summe':<12} {report['soll_gesamt']:>6} {report['ist_gesamt']:>6} "
        f"{sum(r['offen'] for r in report['posten']):>6} "
        f"{sum(r['blockiert'] for r in report['posten']):>10}{flag}"
    )
    if report["soll_gesamt_dokument"] != report["soll_gesamt"]:
        print(
            f"WARNING: kampagne.yaml::soll_gesamt ({report['soll_gesamt_dokument']}) != "
            f"sum of posten.soll ({report['soll_gesamt']})."
        )
    if report["abweichung"]:
        print("MISMATCH detected; see the rows marked '<-- MISMATCH' above.")


def build_launch_args(cell: Cell) -> str:
    """Overlay names plus '--set k=v' pairs, shell-quoted, for the launcher; without `run.zelle=<id>`, which the launcher appends."""
    tokens: list[str] = list(cell.overlays)
    for kv in cell.dotlist:
        tokens.append("--set")
        tokens.append(kv)
    return " ".join(shlex.quote(t) for t in tokens)



def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Cell count per posten, target vs. actual.")
    parser.add_argument("--zelle", default=None, help="Cell id, e.g. suche/mae_vitb16/lr1e-4/s1.")
    parser.add_argument("--launch-args", action="store_true", help="With --zelle: overlay/--set launch arguments.")
    parser.add_argument("--zellen", default=None, metavar="POSTEN", help="Cell ids of this posten, one per line.")
    parser.add_argument("--json", action="store_true", help="Output as JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    try:
        kampagne = load_kampagne()
        cells = expand_all_cells(kampagne)
    except KampagneError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.zelle:
        cell = next((c for c in cells if c.id == args.zelle), None)
        if cell is None:
            print(f"ERROR: cell {args.zelle!r} not found.", file=sys.stderr)
            return 1
        if args.launch_args:
            if cell.blockiert:
                print(
                    f"ERROR: cell {cell.id!r} is {cell.status}; no launch arguments "
                    f"(the launcher would start with an incomplete or wrong dotlist).",
                    file=sys.stderr,
                )
                return 1
            print(build_launch_args(cell))
            if not any(kv.startswith("optim.lr=") for kv in cell.dotlist):
                print("# set optim.lr", file=sys.stderr)
            return 0
        if args.json:
            print(json.dumps(asdict(cell), ensure_ascii=False, indent=2))
            return 0
        print(json.dumps(asdict(cell), ensure_ascii=False, indent=2))
        return 0

    if args.zellen:
        matched = [c.id for c in cells if c.posten == args.zellen]
        if not matched:
            print(f"ERROR: no posten {args.zellen!r} (or 0 cells).", file=sys.stderr)
            return 1
        for cid in matched:
            print(cid)
        return 0

    if args.check:
        report = build_check_report(kampagne, cells)
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            print_check_report(report)
        return 1 if report["abweichung"] else 0

    if args.json:
        print(json.dumps([asdict(c) for c in cells], ensure_ascii=False, indent=2))
        return 0

    print(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
