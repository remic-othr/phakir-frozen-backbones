"""Config utilities: validate an OmegaConf config against a Yamale schema."""

import logging
import tempfile
from pathlib import Path

import yamale
from omegaconf import DictConfig, OmegaConf


logger = logging.getLogger(__name__)


def validate_config_against_schema(
    resolved_cfg: DictConfig,
    schema_path: str | Path,
    mode: str = "warn",
) -> bool:
    """
    Validate a resolved OmegaConf config against a yamale schema.

    Args:
        resolved_cfg: fully merged config (before freeze).
        schema_path: path to the yamale schema.
        mode: "warn" logs drift as WARNING and continues; "hard" raises ValueError on drift.

    Returns:
        True if valid, False if drift was found (warn mode only).

    Raises:
        ValueError: mode="hard" and validation fails, or the config is empty (skeleton guard).

    Quirk: the schemas declare every field `required=False` (partial overlays stay valid) and yamale runs with
    `strict=False`, so an empty config would pass; hence the explicit skeleton guard for 0 top-level keys in hard mode.
    """
    schema_path = str(schema_path)

    # Skeleton guard: an empty config (0 top-level keys) is always a hard error in hard mode; warn mode is unchanged.
    if mode == "hard":
        _cfg_container = OmegaConf.to_container(resolved_cfg, resolve=False) if resolved_cfg is not None else None
        if not _cfg_container:
            raise ValueError(
                "Schema validation failed in HARD mode: config is empty (0 top-level keys). "
                "Skeleton/placeholder configs are rejected in hard mode even though the schema "
                "declares every field required=False."
            )

    try:
        schema = yamale.make_schema(schema_path)
    except Exception as e:
        logger.warning(
            "Schema validation: schema.yaml not loadable (%s); validation skipped",
            e,
        )
        return True  # graceful degradation: schema missing, no abort

    # OmegaConf -> temp YAML -> yamale.make_data (yamale expects a file path)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        # thaw a frozen config temporarily
        _was_readonly = OmegaConf.is_readonly(resolved_cfg)
        if _was_readonly:
            OmegaConf.set_readonly(resolved_cfg, False)
        try:
            OmegaConf.save(resolved_cfg, f)
        finally:
            if _was_readonly:
                OmegaConf.set_readonly(resolved_cfg, True)
        temp_path = f.name

    try:
        data = yamale.make_data(temp_path)
        yamale.validate(schema, data, strict=False)  # extra keys allowed
        logger.info(
            "Config validation PASSED (schema=%s, mode=%s)",
            schema_path,
            mode,
        )
        return True

    except yamale.YamaleError as e:
        error_count = sum(len(r.errors) for r in e.results)
        for result in e.results:
            for error in result.errors:
                logger.warning("Schema-drift: %s", error)

        if mode == "hard":
            raise ValueError(
                f"Schema validation failed in HARD mode ({error_count} error(s)): {e}"
            ) from e

        # warn mode: log, do not abort
        logger.warning(
            "Config validation FAILED (warn mode, %d error(s)); drift logged, run continues. "
            "Use mode='hard' to abort.",
            error_count,
        )
        return False

    finally:
        Path(temp_path).unlink(missing_ok=True)
