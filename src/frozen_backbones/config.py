"""Config loader for the baseline module (OmegaConf + Yamale, always hard validation).

Load path: defaults -> overlays (with `base_overlay:` inheritance) -> CLI dotlist -> schema validation -> freeze ->
write-once `resolved_config.yaml`. One process per run, so no DDP broadcast of run id or directory.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

import yaml
from omegaconf import DictConfig, OmegaConf

from frozen_backbones import config_common as _config_common


# relative to __file__: src/frozen_backbones/config.py -> src/frozen_backbones/ -> src/ -> repository root
_CODE_DIR = Path(__file__).resolve().parent
_MODULE_DIR = _CODE_DIR.parent.parent
_CONF_DIR = _MODULE_DIR / "conf"
_DEFAULT_DEFAULTS_PATH = _CONF_DIR / "defaults.yaml"
_DEFAULT_SCHEMA_PATH = _CONF_DIR / "schema.yaml"
_DEFAULT_OVERLAY_ROOT = _CONF_DIR / "overlays"


class ConfigLoadError(Exception):
    """Error while loading, merging or validating the baseline config."""



def flatten_leaf_keys(container, prefix: str = "") -> set:
    """Flat set of dotted keys of all leaf values of a nested dict; lists are leaves (not split into indices)."""
    keys: set = set()
    if not isinstance(container, dict):
        return keys
    for key, value in container.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            keys |= flatten_leaf_keys(value, prefix=f"{dotted}.")
        else:
            keys.add(dotted)
    return keys


_INCLUDE_RE = re.compile(r"^include\(\s*'([^']+)'")


def _load_schema_documents(schema_path: str | Path) -> tuple[dict, dict]:
    """Load all Yamale multi-documents; returns (top-level doc, {name: fields})."""
    with open(schema_path, encoding="utf-8") as f:
        docs = [d for d in yaml.safe_load_all(f) if d]
    if not docs:
        raise ConfigLoadError(f"schema.yaml is empty: {schema_path}")
    top = docs[0]
    named: dict = {}
    for doc in docs[1:]:
        for name, fields in doc.items():
            named[name] = fields
    return top, named


def _flatten_schema_fields(fields: dict, named: dict, prefix: str = "") -> set:
    """Resolve include('xxx_schema') indirections recursively into dotted leaf keys.

    Every other Yamale validator string (str, int, num, list, enum, bool, map) is a leaf; only `include(...)` descends.
    """
    keys: set = set()
    for key, raw in fields.items():
        dotted = f"{prefix}{key}"
        if isinstance(raw, str):
            match = _INCLUDE_RE.match(raw.strip())
            if match:
                sub_name = match.group(1)
                sub_fields = named.get(sub_name)
                if sub_fields is None:
                    raise ConfigLoadError(
                        f"schema.yaml: include('{sub_name}') referenced by '{dotted}' "
                        f"is not defined as its own document."
                    )
                keys |= _flatten_schema_fields(sub_fields, named, prefix=f"{dotted}.")
                continue
        keys.add(dotted)
    return keys


_RESUME_GUARD_AUSNAHMEN = {("run", "resume"), ("run", "id"), ("run", "name"), ("run", "zweck"), ("run", "evidenz")}


def _resume_config_mismatches(existing: dict, current: dict, path: tuple[str, ...] = ()) -> list[str]:
    """Subset comparison for the resume guard.

    Every leaf of `existing` (the old `resolved_config.yaml`) must carry the same value at the same path in `current`
    (the new merged config). Keys only present in `current` are not compared, and `_RESUME_GUARD_AUSNAHMEN` is exempt.
    Returns the differing dotted paths (empty = no conflict). Only used when `cfg.run.resume == "auto"`; otherwise
    the full write-once guard applies.
    """
    mismatches: list[str] = []
    # Exempt: run.resume (set by this call) and the run identifiers run.id/name/zweck/evidenz (plumbing; run.id may
    # be null at the first start and is set explicitly on resume). run.seed and run.zelle stay in the comparison.
    if path in _RESUME_GUARD_AUSNAHMEN:
        return mismatches
    if isinstance(existing, dict):
        if not isinstance(current, dict):
            return [".".join(path) + " (type differs)"]
        for key, value in existing.items():
            sub_path = path + (key,)
            if sub_path in _RESUME_GUARD_AUSNAHMEN:
                continue
            if key not in current:
                mismatches.append(".".join(sub_path) + " (missing in the new config)")
                continue
            mismatches.extend(_resume_config_mismatches(value, current[key], sub_path))
    else:
        if existing != current:
            mismatches.append(".".join(path))
    return mismatches


def defaults_schema_mirror(
    defaults_path: str | Path = _DEFAULT_DEFAULTS_PATH,
    schema_path: str | Path = _DEFAULT_SCHEMA_PATH,
) -> tuple[set, set]:
    """Flat dotted-key sets from defaults.yaml and schema.yaml (for the mirror test)."""
    defaults_cfg = OmegaConf.load(defaults_path)
    defaults_container = OmegaConf.to_container(defaults_cfg, resolve=False)
    defaults_keys = flatten_leaf_keys(defaults_container)

    top, named = _load_schema_documents(schema_path)
    schema_keys = _flatten_schema_fields(top, named)

    return defaults_keys, schema_keys


def _resolve_overlay_path(name_or_path: str | Path, overlay_root: Path) -> Path:
    """Resolve an overlay name or path to a file path.

    Order: absolute path, path relative to the cwd, path relative to `overlay_root`, name without `.yaml` under it.
    """
    candidate = Path(name_or_path)

    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        raise ConfigLoadError(f"Overlay path not found: {candidate}")

    if candidate.exists():
        return candidate.resolve()

    rel = overlay_root / candidate
    if rel.exists():
        return rel.resolve()

    if not str(name_or_path).endswith(".yaml"):
        with_suffix = overlay_root / f"{name_or_path}.yaml"
        if with_suffix.exists():
            return with_suffix.resolve()

    raise ConfigLoadError(
        f"Overlay '{name_or_path}' not found (neither directly nor under {overlay_root})"
    )


def load_overlay_raw(
    overlay_path: str | Path,
    overlay_root: Path | None = None,
    _seen: frozenset | None = None,
) -> DictConfig:
    """Load an overlay YAML including `base_overlay:` inheritance.

    `base_overlay:` (str or list of names) is removed from the tree before returning; later entries win and the
    overlay itself always wins. Cycles raise ConfigLoadError.
    """
    _seen = _seen or frozenset()
    overlay_path = Path(overlay_path).resolve()

    if str(overlay_path) in _seen:
        raise ConfigLoadError(f"Cyclic base_overlay chain at {overlay_path} ({sorted(_seen)})")
    _seen = _seen | {str(overlay_path)}

    if overlay_root is None:
        overlay_root = _DEFAULT_OVERLAY_ROOT

    if not overlay_path.exists():
        raise ConfigLoadError(f"Overlay file not found: {overlay_path}")

    cfg = OmegaConf.load(overlay_path)
    raw = OmegaConf.to_container(cfg, resolve=False)
    base_key = raw.pop("base_overlay", None) if isinstance(raw, dict) else None
    if base_key is not None:
        cfg = OmegaConf.create(raw)

    if base_key is None:
        base_keys: list = []
    elif isinstance(base_key, str):
        base_keys = [base_key]
    elif isinstance(base_key, list):
        base_keys = base_key
    else:
        raise ConfigLoadError(
            f"base_overlay in {overlay_path} must be str or list, "
            f"was {type(base_key).__name__}"
        )

    if not base_keys:
        return cfg

    base_cfg = OmegaConf.create({})
    for bk in base_keys:
        base_path = _resolve_overlay_path(bk, overlay_root)
        child_cfg = load_overlay_raw(base_path, overlay_root, _seen)
        base_cfg = OmegaConf.merge(base_cfg, child_cfg)

    return OmegaConf.merge(base_cfg, cfg)


def load_config(
    overlays: list[str] | None = None,
    dotlist: list[str] | None = None,
    run_base_dir: str | None = None,
    persist: bool = True,
    defaults_path: str | Path = _DEFAULT_DEFAULTS_PATH,
    schema_path: str | Path = _DEFAULT_SCHEMA_PATH,
) -> tuple[DictConfig, str, Path | None]:
    """Load, merge, validate (Yamale hard) and freeze the baseline config.

    Pipeline: defaults (struct) -> overlays (with `base_overlay` inheritance, in call order) -> CLI dotlist ->
    schema validation -> freeze (readonly + struct) -> run_id ("YYYYMMDDTHHMMSSZ_<run.name>", UTC, or `run.id`
    verbatim) -> run_dir -> write-once `resolved_config.yaml` (persist=True; compare-and-fail against an existing file).

    Args:
        overlays: overlay paths or names in merge order (later wins); names resolve cwd-relative first, then under
            `conf/overlays/`.
        dotlist: CLI overrides, e.g. ["optim.lr=3.16e-4", "data.fold=fold_v01"].
        run_base_dir: used directly as run_dir if set; otherwise `paths.output_root/<run_id>`.
        persist: write `resolved_config.yaml` and activate the write-once guard; with False, run_dir is only set
            if `run_base_dir` is passed.
        defaults_path / schema_path: alternative paths for tests.

    Returns:
        (cfg, run_id, run_dir); run_dir is None if neither `run_base_dir` nor persist=True is given.

    Raises:
        ConfigLoadError: missing files, cycles, schema violation or a write-once conflict.
    """
    try:
        defaults_path = Path(defaults_path)
        schema_path = Path(schema_path)

        if not defaults_path.exists():
            raise ConfigLoadError(f"defaults.yaml not found: {defaults_path}")
        cfg = OmegaConf.load(defaults_path)
        OmegaConf.set_struct(cfg, True)

        overlay_root = defaults_path.resolve().parent / "overlays"
        for overlay in overlays or []:
            overlay_path = _resolve_overlay_path(overlay, overlay_root)
            overlay_cfg = load_overlay_raw(overlay_path, overlay_root=overlay_root)
            cfg = OmegaConf.merge(cfg, overlay_cfg)

        if dotlist:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(dotlist))

        OmegaConf.resolve(cfg)

        if not schema_path.exists():
            raise ConfigLoadError(f"schema.yaml not found: {schema_path}")
        _config_common.validate_config_against_schema(cfg, schema_path=str(schema_path), mode="hard")

        # run.id, if set, is used verbatim as run_id so external run registries and run_dir share one identifier.
        if cfg.run.id is not None:
            run_id = str(cfg.run.id)
        else:
            run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{cfg.run.name}"

        run_dir: Path | None = None
        if run_base_dir is not None:
            run_dir = Path(run_base_dir).resolve()
        elif persist:
            run_dir = Path(cfg.paths.output_root).resolve() / run_id

        OmegaConf.set_readonly(cfg, True)
        OmegaConf.set_struct(cfg, True)

        if persist:
            if run_dir is None:
                raise ConfigLoadError("persist=True needs run_base_dir or paths.output_root.")
            run_dir.mkdir(parents=True, exist_ok=True)
            resolved_path = run_dir / "resolved_config.yaml"

            OmegaConf.set_readonly(cfg, False)
            try:
                if resolved_path.exists():
                    existing = OmegaConf.to_container(OmegaConf.load(resolved_path), resolve=True)
                    current = OmegaConf.to_container(cfg, resolve=True)
                    if cfg.run.resume == "auto":
                        # Resume guard: subset comparison instead of full equality. run.resume itself may differ and
                        # keys unknown to the old resolved_config.yaml are ignored; any real deviation still aborts.
                        mismatches = _resume_config_mismatches(existing, current)
                        if mismatches:
                            raise ConfigLoadError(
                                f"Resume-Guard: {resolved_path} differs from the current config "
                                f"(except run.resume); refusing to resume with a different config. "
                                f"Differing keys: {mismatches[:20]}"
                                + (f" (+{len(mismatches) - 20} more)" if len(mismatches) > 20 else "")
                            )
                    elif existing != current:
                        raise ConfigLoadError(
                            f"Write-once guard: {resolved_path} already exists and differs from the current "
                            f"config; not overwriting. Choose a new run_dir or inspect the existing file."
                        )
                    # Identical (or resume guard passed): the existing file stays as the record of the original start.
                else:
                    with open(resolved_path, "w", encoding="utf-8") as f:
                        OmegaConf.save(cfg, f)
            finally:
                OmegaConf.set_readonly(cfg, True)

        return cfg, run_id, run_dir

    except ConfigLoadError:
        raise
    except Exception as exc:
        raise ConfigLoadError(f"Loading the config failed: {exc}") from exc
