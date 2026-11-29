"""`Trainer` runs end to end (functional check, not a performance check).

Marked `gpu`, `weights`, `data`: needs a GPU, real foundation-model weights (`dinov2_vitb14_reg4_generic`) and real image/mask files. `mlflow.enabled=false`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
import torch
from omegaconf import OmegaConf


pytestmark = [pytest.mark.gpu, pytest.mark.weights, pytest.mark.data]

_BACKBONE_KEY = "dinov2_vitb14_reg4_generic"
_TIMEOUT_S = 600
_CUDA_DEVICE = "0"  # eine einzelne Karte per CUDA_VISIBLE_DEVICES (Shared-GPU-Policy).


@pytest.mark.parametrize(
    "case_id, overlays, expected_regime",
    [
        ("patch14_bild-default", ["backbone/dinov2_vitb14_reg4_generic"], "patch14_bild"),
        (
            "patch14_tokengitter-gegenarm",
            ["backbone/dinov2_vitb14_reg4_generic", "gegenarm_tokengitter"],
            "patch14_tokengitter",
        ),
    ],
)
def test_trainer_smoke(tmp_path, case_id, overlays, expected_regime):
    if not torch.cuda.is_available():
        pytest.skip("Kein CUDA verfügbar.")

    # run_dir vorhersagbar machen: der CLI-Einstieg (train.py::main) kennt kein
    # run_base_dir-Argument, ruft load_config() also mit persist=True und ohne
    # run_base_dir auf. Dann gilt config.py:298-302 -> run_dir = paths.output_root/
    # run_id, und run_id = str(cfg.run.id) woertlich, wenn run.id gesetzt ist
    # (config.py:293f). Beides unten per --set erzwungen.
    output_root = tmp_path.resolve()
    run_dir = output_root / case_id

    argv = [sys.executable, "-m", "frozen_backbones.train.train"]
    for overlay in overlays:
        argv += ["--overlay", overlay]
    dotlist = [
        "budget.seen_images=64",
        "budget.batch_size=8",
        "budget.eval_points=1",
        "mlflow.enabled=false",
        "data.role=final_hidden",
        f"backbone.key={_BACKBONE_KEY}",
        f"run.name=trainer_smoke_{case_id}",
        "run.zweck=Trainer-Smoke (test_trainer_smoke.py)",
        "run.evidenz=evidence/test_trainer_smoke",
        f"run.id={case_id}",
        f"paths.output_root={output_root}",
    ]
    for kv in dotlist:
        argv += ["--set", kv]

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": _CUDA_DEVICE}
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=_TIMEOUT_S, env=env)
    assert proc.returncode == 0, (
        f"[{case_id}] CLI-Lauf fehlgeschlagen (exit {proc.returncode}).\n"
        f"--- stderr (Ende) ---\n{proc.stderr[-4000:]}\n"
        f"--- stdout (Ende) ---\n{proc.stdout[-2000:]}"
    )

    assert run_dir.is_dir(), f"[{case_id}] run_dir {run_dir} wurde nicht angelegt."

    resolved_path = run_dir / "resolved_config.yaml"
    assert resolved_path.is_file(), f"[{case_id}] resolved_config.yaml fehlt in {run_dir}."
    resolved_cfg = OmegaConf.load(resolved_path)
    # Merge-Reihenfolge-Kontrakt des Gegenarm-Overlays (s. dessen eigenen Kopf):
    # muss NACH dem Backbone-Overlay stehen, sonst gewinnt patch14_bild wieder.
    assert resolved_cfg.input.regime == expected_regime, (
        f"[{case_id}] input.regime={resolved_cfg.input.regime!r}, erwartet "
        f"{expected_regime!r} — Overlay-Reihenfolge pruefen (gegenarm_tokengitter "
        f"muss NACH dem Backbone-Overlay stehen)."
    )

    assert not (run_dir / "eval_points.jsonl").exists(), "the public trainer writes no eval_points.jsonl"

    ckpt_path = run_dir / "ckpt_64.pt"
    assert ckpt_path.is_file(), f"[{case_id}] Checkpoint {ckpt_path} fehlt."
    # Plain file load instead of load_checkpoint: building a model would need CUDA/FM weights in the pytest
    # process itself, which the process isolation above avoids. Loadability into a model is not checked here.
    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert int(ckpt["seen_images"]) == 64

    param_groups_path = run_dir / "param_groups.json"
    assert param_groups_path.is_file()
    manifest = json.loads(param_groups_path.read_text(encoding="utf-8"))
    backbone_entries = [e for e in manifest if e["lr_group"] == "backbone"]
    # Stage 1 (frozen): the backbone has no requires_grad=True and build_param_groups skips frozen
    # parameters, so no backbone groups are expected.
    assert backbone_entries == []
    head_entries = [e for e in manifest if e["lr_group"] == "head"]
    assert head_entries, f"[{case_id}] param_groups.json enthält keine 'head'-Einträge."
