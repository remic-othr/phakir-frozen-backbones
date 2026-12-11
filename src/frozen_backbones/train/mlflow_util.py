"""MLflow integration of the training loop: run context, parameter and metric logging.

`mlflow.enabled=false` makes `start_run` yield `None` without importing `mlflow` or touching
any tracking server. `log_params_flat`/`log_metrics` detect this state via
`mlflow.active_run() is None`, independent of the order in which `start_run` was called.
With an empty `mlflow.tracking_uri` MLflow falls back to its local `./mlruns` store.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path


def _active_mlflow():
    """The imported `mlflow` module if a run is active, else `None`; never imports `mlflow` itself.

    `start_run`/`resume_run` import it only for `mlflow.enabled=true`, so training runs without the
    optional extra `tracking` installed.
    """
    mlflow = sys.modules.get("mlflow")
    if mlflow is None or mlflow.active_run() is None:
        return None
    return mlflow


def _git_commit() -> str:
    """`GIT_COMMIT` env var, else `git rev-parse HEAD` in the repository, else "unknown"."""
    env = os.environ.get("GIT_COMMIT", "").strip()
    if env:
        return env
    try:
        out = subprocess.run(
            ["git", "-C", str(Path(__file__).resolve().parents[3]), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _pflichttags(modul: str) -> dict:
    """Sets the tags modul/git_commit on the active run; never aborts."""
    import mlflow

    tags = {"modul": modul, "git_commit": _git_commit()}
    mlflow.set_tags({k: str(v) for k, v in tags.items() if v not in (None, "")})
    return tags


def _set_tracking(cfg) -> None:
    """Sets the tracking URI only if one is configured (empty = MLflow default, local store)."""
    import mlflow

    if cfg.mlflow.tracking_uri:
        mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)


@contextlib.contextmanager
def start_run(cfg, run_id: str) -> Iterator[object | None]:
    """Starts the MLflow run of this training run; no-op (yields `None`) if `mlflow.enabled=false`.

    Sets the tags modul/git_commit and, if `cfg.run.zelle` is set, the tag "zelle".
    """
    if not cfg.mlflow.enabled:
        yield None
        return

    import mlflow

    _set_tracking(cfg)

    with mlflow.start_run(run_name=run_id) as run:
        _pflichttags(modul="baseline")
        if cfg.run.zelle is not None:
            mlflow.set_tag("zelle", str(cfg.run.zelle))
        yield run


@contextlib.contextmanager
def resume_run(
    cfg, mlflow_run_id: str, resumed_from: str | None = None
) -> Iterator[object | None]:
    """Re-open the existing MLflow run of this training run (one run spans training and final evaluation).

    Unlike `start_run` it sets no mandatory tags again. If `resumed_from` is given (e.g. "ckpt_512000.pt"),
    tag `resumed_from` is set and tag `resume_count` incremented. No-op (yields None) if `mlflow.enabled=false`.
    """
    if not cfg.mlflow.enabled:
        yield None
        return

    import mlflow

    _set_tracking(cfg)

    with mlflow.start_run(run_id=mlflow_run_id) as run:
        if resumed_from is not None and run is not None:
            previous_count = 0
            try:
                previous_count = int(run.data.tags.get("resume_count", "0"))
            except (AttributeError, ValueError, TypeError):
                previous_count = 0
            mlflow.set_tag("resumed_from", str(resumed_from))
            mlflow.set_tag("resume_count", str(previous_count + 1))
        yield run


def log_params_flat(cfg) -> None:
    """Log all leaf values of `cfg` as MLflow params (keys from `flatten_leaf_keys`); no-op without an active run."""
    mlflow = _active_mlflow()
    if mlflow is None:
        return

    from omegaconf import OmegaConf

    from frozen_backbones.config import flatten_leaf_keys

    container = OmegaConf.to_container(cfg, resolve=True)
    keys = flatten_leaf_keys(container)

    flat: dict[str, object] = {}
    for key in keys:
        value = container
        for part in key.split("."):
            value = value[part]
        flat[key] = value

    # MLflow limits param values to 500 characters; truncate rather than fail the run.
    mlflow.log_params({k: str(v)[:500] for k, v in flat.items()})


def log_extra_params(params: dict) -> None:
    """Log values not derived from `cfg` (e.g. `backbone.taps_effektiv`), truncated to 500 characters; no-op without an active run."""
    mlflow = _active_mlflow()
    if mlflow is None:
        return
    mlflow.log_params({k: str(v)[:500] for k, v in params.items()})


def log_metrics(metrics: dict, step: int) -> None:
    """Log `metrics` at `step` (seen images); no-op without an active run.

    Bool values become int (0/1) because the MLflow client rejects raw bools; the caller's dict is unchanged."""
    mlflow = _active_mlflow()
    if mlflow is None:
        return
    sanitized = {k: (int(v) if isinstance(v, bool) else v) for k, v in metrics.items()}
    mlflow.log_metrics(sanitized, step=step)
