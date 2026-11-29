"""Resuming killed trainings: atomic checkpoints, `ckpt_last.pt`, rotation, RNG/scheduler state, `find_resume_checkpoint`, `run.resume=auto`, config subset comparison and `RepeatFactorSampler(resume_from_index=...)`.

Part (a) is CPU-only; part (b) kills and resumes a real training run.
"""

from __future__ import annotations

import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from frozen_backbones.config import _resume_config_mismatches  # noqa: E402
from frozen_backbones.data.sampler import RepeatFactorSampler  # noqa: E402
from frozen_backbones.models.model import BaselineModel  # noqa: E402
from frozen_backbones.tests_support import load_full_cfg, make_dummy_backbone  # noqa: E402
from frozen_backbones.train.loop import (  # noqa: E402
    find_resume_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from frozen_backbones.train.optim import (  # noqa: E402
    build_optimizer,
    build_param_groups,
    build_scheduler,
)


# =================================================================================================
# Teil (a) — CPU
# =================================================================================================


def _tiny_model_optimizer_scheduler():
    """Minimal real (not mocked) `BaselineModel` + AdamW + PolyLR on CPU."""
    cfg = load_full_cfg()
    backbone = make_dummy_backbone(d_model=cfg.head.d_model)
    model = BaselineModel(backbone, cfg.head, cfg.loss)
    groups, _manifest = build_param_groups(
        model, lr=1.0e-4, weight_decay=0.05, wd_norm_embed=0.0, backbone_lr_mult=0.1
    )
    optimizer = build_optimizer(groups, cfg.optim)
    scheduler = build_scheduler(optimizer, cfg.optim, total_steps=100)
    return model, optimizer, scheduler


# --------------------------------------------------------------------------- save_checkpoint ---


def test_save_checkpoint_is_atomic_no_tmp_left_and_ckpt_last_tracks_latest(tmp_path):
    model, optimizer, scheduler = _tiny_model_optimizer_scheduler()

    ckpt_a = tmp_path / "ckpt_16.pt"
    save_checkpoint(ckpt_a, model, optimizer, seen_images=16, stage="frozen", scheduler=scheduler)

    assert ckpt_a.is_file()
    assert not ckpt_a.with_name(ckpt_a.name + ".tmp").exists()
    ckpt_last = tmp_path / "ckpt_last.pt"
    assert ckpt_last.is_symlink()
    assert not (tmp_path / "ckpt_last.pt.tmp").exists()
    assert os.readlink(ckpt_last) == "ckpt_16.pt"

    ckpt_b = tmp_path / "ckpt_32.pt"
    save_checkpoint(ckpt_b, model, optimizer, seen_images=32, stage="frozen", scheduler=scheduler)

    assert ckpt_b.is_file()
    assert not ckpt_b.with_name(ckpt_b.name + ".tmp").exists()
    # Diskriminierend: ckpt_last MUSS auf den NEUEN Checkpoint zeigen, nicht (mehr) auf
    # den alten — ein Bug, der ckpt_last beim zweiten Aufruf unveraendert liesse, wuerde
    # diese Zeile zum Scheitern bringen.
    assert os.readlink(ckpt_last) == "ckpt_32.pt"
    assert not (tmp_path / "ckpt_last.pt.tmp").exists()

    # Reales Laden (kein Datei-Peek): seen_images kommt korrekt zurueck.
    seen = load_checkpoint(ckpt_last, model, optimizer=optimizer, scheduler=scheduler)
    assert seen == 32


def test_save_checkpoint_carries_rng_state_and_no_adapter_key(tmp_path):
    """The checkpoint stores RNG state and no "lora" key (the backbone is frozen and not stored)."""
    model, optimizer, _scheduler = _tiny_model_optimizer_scheduler()
    ckpt_path = tmp_path / "ckpt_8.pt"
    save_checkpoint(ckpt_path, model, optimizer, seen_images=8, stage="frozen")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "lora" not in ckpt
    assert "rng" in ckpt
    for key in ("torch_cpu", "numpy", "python"):
        assert key in ckpt["rng"]


# -------------------------------------------------------------------- find_resume_checkpoint ---


def test_find_resume_checkpoint_picks_numerically_not_alphabetically_latest(tmp_path):
    """ckpt_9.pt vs ckpt_10.pt: a string sort would pick ckpt_9.pt; the numeric maximum must win."""
    (tmp_path / "ckpt_9.pt").write_bytes(b"x")
    (tmp_path / "ckpt_10.pt").write_bytes(b"x")

    result = find_resume_checkpoint(tmp_path)
    assert result == tmp_path / "ckpt_10.pt", f"erwarte numerisch juengsten ckpt_10.pt, war {result}"


def test_find_resume_checkpoint_ignores_orphaned_tmp_files(tmp_path):
    (tmp_path / "ckpt_5.pt").write_bytes(b"x")
    # Verwaister .tmp-Rest eines durch SIGKILL unterbrochenen Schreibvorgangs — darf
    # NIE als Kandidat gewaehlt werden (auch nicht, wenn seine "Zahl" hoeher waere).
    (tmp_path / "ckpt_99.pt.tmp").write_bytes(b"x")

    result = find_resume_checkpoint(tmp_path)
    assert result == tmp_path / "ckpt_5.pt"


def test_find_resume_checkpoint_none_when_only_tmp_present(tmp_path):
    (tmp_path / "ckpt_99.pt.tmp").write_bytes(b"x")
    assert find_resume_checkpoint(tmp_path) is None


def test_find_resume_checkpoint_none_on_empty_dir(tmp_path):
    assert find_resume_checkpoint(tmp_path) is None


def test_find_resume_checkpoint_prefers_ckpt_last_over_numeric_candidates(tmp_path):
    """`ckpt_last.pt` wins even when it points to the older checkpoint; the function trusts the symlink."""
    (tmp_path / "ckpt_5.pt").write_bytes(b"x")
    (tmp_path / "ckpt_50.pt").write_bytes(b"x")
    (tmp_path / "ckpt_last.pt").symlink_to("ckpt_5.pt")

    result = find_resume_checkpoint(tmp_path)
    assert result == tmp_path / "ckpt_last.pt"


# ------------------------------------------------------------------------------- RNG-Rundtrip ---


def test_rng_states_restored_exactly_after_load_checkpoint(tmp_path):
    """torch, numpy and python RNG states after `load_checkpoint(..., restore_rng=True)` are identical to the saved ones (checked via the next draw per stream)."""
    model, optimizer, scheduler = _tiny_model_optimizer_scheduler()

    torch.manual_seed(12345)
    np.random.seed(12345)
    random.seed(12345)
    # Zustand "verunreinigen", damit der Test nicht zufaellig gegen den Ausgangszustand
    # eines frischen Seeds testet.
    torch.rand(7)
    np.random.rand(7)
    for _ in range(7):
        random.random()

    ckpt_path = tmp_path / "ckpt_rng.pt"
    save_checkpoint(ckpt_path, model, optimizer, seen_images=1, stage="frozen", scheduler=scheduler)

    # Erwartete naechste Werte je Stream — Zustand direkt NACH dem Speichern.
    expected_torch = torch.rand(3)
    expected_numpy = np.random.rand(3)
    expected_python = [random.random() for _ in range(3)]

    # Streams WEITER verunreinigen (mehrere weitere Ziehungen), damit ein Test, der
    # restore_rng vergisst, tatsaechlich divergente Werte saehe.
    torch.rand(11)
    np.random.rand(11)
    for _ in range(11):
        random.random()

    load_checkpoint(ckpt_path, model, optimizer=optimizer, scheduler=scheduler, restore_rng=True)

    actual_torch = torch.rand(3)
    actual_numpy = np.random.rand(3)
    actual_python = [random.random() for _ in range(3)]

    assert torch.equal(actual_torch, expected_torch)
    assert np.array_equal(actual_numpy, expected_numpy)
    assert actual_python == expected_python


def test_load_checkpoint_without_restore_rng_leaves_rng_untouched(tmp_path):
    """`restore_rng=False` (default) must not touch the RNG state."""
    model, optimizer, scheduler = _tiny_model_optimizer_scheduler()
    torch.manual_seed(999)
    ckpt_path = tmp_path / "ckpt_norestore.pt"
    save_checkpoint(ckpt_path, model, optimizer, seen_images=1, stage="frozen", scheduler=scheduler)

    torch.manual_seed(1)  # RNG jetzt auf einen bekannten ANDEREN Zustand
    expected = torch.rand(3)  # was ohne restore_rng als naechstes kaeme

    torch.manual_seed(1)
    load_checkpoint(ckpt_path, model, optimizer=optimizer, scheduler=scheduler, restore_rng=False)
    actual = torch.rand(3)

    assert torch.equal(actual, expected)


# --------------------------------------------------------------------- _resume_config_mismatches ---


def test_resume_config_mismatches_missing_key_in_old_is_not_a_mismatch():
    """A key newly introduced since (only in `current`) is not a mismatch."""
    existing = {"budget": {"seen_images": 64}, "run": {"resume": None}}
    current = {
        "budget": {"seen_images": 64, "checkpoint_every_images": 128000},
        "run": {"resume": "auto"},
    }
    assert _resume_config_mismatches(existing, current) == []


def test_resume_config_mismatches_changed_value_is_a_mismatch():
    """A real value change (optim.lr) must show up as a mismatch."""
    existing = {"optim": {"lr": 1.0e-4}, "run": {"resume": None}}
    current = {"optim": {"lr": 3.0e-4}, "run": {"resume": "auto"}}
    mismatches = _resume_config_mismatches(existing, current)
    assert mismatches == ["optim.lr"]


def test_resume_config_mismatches_run_resume_itself_is_always_excluded():
    existing = {"run": {"resume": None, "seed": 1}}
    current = {"run": {"resume": "auto", "seed": 1}}
    assert _resume_config_mismatches(existing, current) == []


def test_resume_config_mismatches_key_removed_in_current_is_a_mismatch():
    existing = {"data": {"role": "vorlauf"}, "run": {"resume": None}}
    current = {"data": {}, "run": {"resume": "auto"}}
    mismatches = _resume_config_mismatches(existing, current)
    assert mismatches == ["data.role (missing in the new config)"]


def test_resume_config_mismatches_type_change_reported():
    existing = {"input": {"regime": {"nested": 1}}, "run": {"resume": None}}
    current = {"input": {"regime": "patch14_bild"}, "run": {"resume": "auto"}}
    mismatches = _resume_config_mismatches(existing, current)
    assert mismatches == ["input.regime (type differs)"]


# ---------------------------------------------------------------------- RepeatFactorSampler ---


def test_repeat_factor_sampler_resume_from_index_continues_sequence_across_epoch_boundary():
    """`resume_from_index=k` equals the continuation from index k of the non-resumed sequence, across the epoch boundary (integral factors, epoch length 7)."""
    factors = np.array([1.0, 2.0, 1.0, 3.0])
    seed = 42
    epoch_len = 7  # sum(floor(factors)) bei frac==0 ueberall
    k = 10  # > 1 Epoche (7), < 2 Epochen (14) -> echter Epochenuebergang

    full_seq = []
    full_iter = iter(RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=seed))
    for _ in range(4 * epoch_len):
        full_seq.append(next(full_iter))

    resumed_seq = []
    resumed_iter = iter(
        RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=seed, resume_from_index=k)
    )
    for _ in range(2 * epoch_len):
        resumed_seq.append(next(resumed_iter))

    assert resumed_seq == full_seq[k : k + 2 * epoch_len]
    # Gegenprobe: OHNE Resume (k=0) waere die Sequenz NICHT identisch zur verschobenen
    # Sequenz — sonst wuerde ein no-op-resume_from_index diesen Test trivial bestehen.
    assert resumed_seq != full_seq[: 2 * epoch_len]


def test_repeat_factor_sampler_resume_from_index_zero_is_unchanged_default():
    factors = np.array([1.0, 2.0, 1.0, 3.0])
    baseline_seq = list(
        _take(iter(RepeatFactorSampler(factors, rng=np.random.default_rng(0), seed=7)), 20)
    )
    explicit_zero_seq = list(
        _take(
            iter(
                RepeatFactorSampler(
                    factors, rng=np.random.default_rng(0), seed=7, resume_from_index=0
                )
            ),
            20,
        )
    )
    assert baseline_seq == explicit_zero_seq


def _take(it, n):
    for _ in range(n):
        yield next(it)


# =================================================================================================
# Teil (b) — GPU-Smoke (echter Trainingslauf, SIGKILL, Resume, Negativfall)
# =================================================================================================

pytestmark_gpu = [pytest.mark.gpu, pytest.mark.weights, pytest.mark.data]

_BACKBONE_KEY = "dinov2_vitb14_reg4_generic"
_TIMEOUT_S = 600
_RUN_NAME = "resume_smoke"


def _freest_cuda_index() -> str:
    """Card with the most free memory, determined at run time."""
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=30,
    )
    best_idx, best_free = "0", -1
    for line in out.stdout.strip().splitlines():
        idx_s, free_s = [p.strip() for p in line.split(",")]
        if int(free_s) > best_free:
            best_idx, best_free = idx_s, int(free_s)
    return best_idx


def _train_argv(
    output_root: Path,
    extra_dotlist: list[str],
    run_name: str = _RUN_NAME,
    eval_points: int = 1,
) -> list[str]:
    dotlist = [
        "budget.seen_images=64",
        "budget.batch_size=8",
        f"budget.eval_points={eval_points}",
        "budget.checkpoint_every_images=16",
        "mlflow.enabled=false",
        "data.role=final_hidden",
        f"backbone.key={_BACKBONE_KEY}",
        f"run.name={run_name}",
        "run.zweck=Resume-Smoke (test_resume.py)",
        "run.evidenz=evidence/test_resume",
        f"run.id={run_name}",
        f"paths.output_root={output_root}",
    ] + extra_dotlist
    argv = [sys.executable, "-m", "frozen_backbones.train.train", "--overlay", f"backbone/{_BACKBONE_KEY}"]
    for kv in dotlist:
        argv += ["--set", kv]
    return argv


def _numeric_ckpt_files(run_dir: Path) -> list[Path]:
    return sorted(
        (p for p in run_dir.glob("ckpt_*.pt") if p.stem.split("_", 1)[-1].isdigit()),
        key=lambda p: int(p.stem.split("_", 1)[1]),
    )


@pytest.mark.gpu
@pytest.mark.weights
@pytest.mark.data
def test_resume_after_sigkill_continues_and_finishes(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("Kein CUDA verfuegbar.")

    output_root = tmp_path.resolve()
    run_dir = output_root / _RUN_NAME
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": _freest_cuda_index()}

    # ---- Lauf A: normaler Start, per SIGKILL bei seen_images>=32 getoetet ----------
    argv_a = _train_argv(output_root, [])
    proc_a = subprocess.Popen(
        argv_a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    )
    try:
        ckpt_32 = run_dir / "ckpt_32.pt"
        deadline = time.time() + _TIMEOUT_S
        while time.time() < deadline:
            if ckpt_32.is_file():
                # Kleine Sicherheitsmarge: _update_ckpt_last (Symlink-Flip) laeuft im
                # selben Thread UNMITTELBAR nach dem torch.save/os.replace des
                # Checkpoints selbst — 50ms decken diesen Rest-Abstand sicher ab, ohne
                # dass Lauf A in der Zwischenzeit nennenswert weiterkommt.
                time.sleep(0.05)
                break
            if proc_a.poll() is not None:
                pytest.fail(
                    f"Lauf A beendete sich VOR ckpt_32.pt (exit {proc_a.returncode}):\n"
                    f"{proc_a.stdout.read()[-4000:]}"
                )
            time.sleep(0.2)
        else:
            pytest.fail(f"Timeout: ckpt_32.pt erschien nicht unter {run_dir} innerhalb {_TIMEOUT_S}s")

        os.kill(proc_a.pid, signal.SIGKILL)
        proc_a.wait(timeout=30)
    finally:
        if proc_a.poll() is None:
            proc_a.kill()
            proc_a.wait(timeout=30)

    # Robust against kill timing: ckpt_16.pt could already be rotated if run A reached ckpt_48.pt before
    # the SIGKILL, so only what the poll condition guarantees is checked: ckpt_32.pt exists and at least
    # two numbered checkpoints are present (rotation deletes only at the third intermediate checkpoint).
    assert ckpt_32.is_file()
    assert len(_numeric_ckpt_files(run_dir)) >= 2, (
        f"erwarte >=2 nummerierte Checkpoints nach dem Kill bei ckpt_32.pt, habe "
        f"{[p.name for p in _numeric_ckpt_files(run_dir)]}"
    )
    assert not (run_dir / "ckpt_64.pt").exists(), "ckpt_64.pt exists after run A although it was killed at seen<=48."

    # ---- Lauf B: run.resume=auto, gleiche run.id -> setzt fort und beendet regulaer --
    argv_b = _train_argv(output_root, ["run.resume=auto"])
    proc_b = subprocess.run(argv_b, capture_output=True, text=True, timeout=_TIMEOUT_S, env=env)
    combined_b = proc_b.stdout + proc_b.stderr
    assert proc_b.returncode == 0, (
        f"Lauf B (Resume) fehlgeschlagen (exit {proc_b.returncode}).\n"
        f"--- Ende Output ---\n{combined_b[-4000:]}"
    )

    resume_match = re.search(r"RESUME von \S+ \(seen_images=(\d+)\)", combined_b)
    assert resume_match, f"Log enthaelt keine 'RESUME von ... (seen_images=N)'-Zeile:\n{combined_b[-4000:]}"
    resumed_from = int(resume_match.group(1))
    assert resumed_from in (16, 32), f"unerwarteter Fortsetz-Stand seen_images={resumed_from}"

    assert not (run_dir / "eval_points.jsonl").exists(), "the public trainer writes no eval_points.jsonl"
    assert (run_dir / "ckpt_64.pt").is_file(), "Checkpoint of the final measurement point (seen_images=64) is missing."

    leftover_tmp = list(run_dir.glob("**/*.tmp"))
    assert leftover_tmp == [], f"verwaiste .tmp-Dateien im run_dir nach erfolgreichem Resume: {leftover_tmp}"

    # Rotation across the resume boundary: intermediate checkpoints over the whole run are 16, 32, 48;
    # 48 is written after the resume, and run B rebuilds the rotation list from run_dir, so ckpt_16.pt must
    # be rotated away. ckpt_32/ckpt_48 stay (newest two); ckpt_64 is the final measurement-point checkpoint (not rotated).
    final_numeric = {p.name for p in _numeric_ckpt_files(run_dir)}
    assert final_numeric == {"ckpt_32.pt", "ckpt_48.pt", "ckpt_64.pt"}, (
        f"Rotation ueber die Resume-Grenze falsch — erwarte {{ckpt_32.pt, ckpt_48.pt, "
        f"ckpt_64.pt}} (ckpt_16.pt rotiert), habe {sorted(final_numeric)}"
    )
    ckpt_last = run_dir / "ckpt_last.pt"
    assert ckpt_last.is_symlink()
    assert os.readlink(ckpt_last) == "ckpt_64.pt"


@pytest.mark.gpu
@pytest.mark.weights
@pytest.mark.data
def test_resume_with_changed_optim_lr_aborts(tmp_path):
    """`run.resume=auto` with an existing `resolved_config.yaml` but a changed `optim.lr` must abort before any training step."""
    if not torch.cuda.is_available():
        pytest.skip("Kein CUDA verfuegbar.")

    output_root = tmp_path.resolve()
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": _freest_cuda_index()}

    # Erststart: sehr kurzes Budget, laeuft uebers vollstaendige Budget durch (schreibt
    # resolved_config.yaml) -- braucht keinen Kill, nur die Datei auf Platte.
    argv_first = _train_argv(output_root, ["budget.seen_images=8", "budget.eval_points=1"])
    proc_first = subprocess.run(argv_first, capture_output=True, text=True, timeout=_TIMEOUT_S, env=env)
    assert proc_first.returncode == 0, (
        f"Erststart (fuer den Negativfall-Testaufbau) fehlgeschlagen:\n"
        f"{(proc_first.stdout + proc_first.stderr)[-3000:]}"
    )

    argv_resume_bad_lr = _train_argv(
        output_root, ["run.resume=auto", "optim.lr=9.9e-2"]
    )
    proc_bad = subprocess.run(argv_resume_bad_lr, capture_output=True, text=True, timeout=_TIMEOUT_S, env=env)
    combined_bad = proc_bad.stdout + proc_bad.stderr

    assert proc_bad.returncode != 0, (
        f"Resume mit geaenderter optim.lr haette abbrechen muessen, exit war 0.\n{combined_bad[-3000:]}"
    )
    assert "Resume-Guard" in combined_bad, (
        f"Abbruchmeldung nennt nicht 'Resume-Guard':\n{combined_bad[-3000:]}"
    )
    assert "optim.lr" in combined_bad


@pytest.mark.gpu
@pytest.mark.weights
@pytest.mark.data
def test_resume_fast_forwards_eval_pointer_without_duplicate_checkpoints(tmp_path):
    """Measurement points passed before the kill are not repeated after resume (eval_points=4, kill after ckpt_32).

    A pointer that is not fast-forwarded would fire at seen_images=40 and leave a `ckpt_40.pt` behind.
    """
    if not torch.cuda.is_available():
        pytest.skip("No CUDA available.")

    run_name = "resume_smoke_eval_pointer"
    output_root = tmp_path.resolve()
    run_dir = output_root / run_name
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": _freest_cuda_index()}

    # checkpoint_every_images=16 coincides with every measurement threshold, so all checkpoints
    # before the final one come from `_eval_point` (rotation: newest two).
    argv_a = _train_argv(output_root, [], run_name=run_name, eval_points=4)
    proc_a = subprocess.Popen(
        argv_a, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    )
    try:
        ckpt_32 = run_dir / "ckpt_32.pt"
        deadline = time.time() + _TIMEOUT_S
        while time.time() < deadline:
            if ckpt_32.is_file():
                time.sleep(0.05)
                break
            if proc_a.poll() is not None:
                pytest.fail(
                    f"Run A ended before ckpt_32.pt (exit {proc_a.returncode}):\n"
                    f"{proc_a.stdout.read()[-4000:]}"
                )
            time.sleep(0.2)
        else:
            pytest.fail(f"Timeout: ckpt_32.pt did not appear under {run_dir} within {_TIMEOUT_S}s")

        os.kill(proc_a.pid, signal.SIGKILL)
        proc_a.wait(timeout=30)
    finally:
        if proc_a.poll() is None:
            proc_a.kill()
            proc_a.wait(timeout=30)

    argv_b = _train_argv(output_root, ["run.resume=auto"], run_name=run_name, eval_points=4)
    proc_b = subprocess.run(argv_b, capture_output=True, text=True, timeout=_TIMEOUT_S, env=env)
    combined_b = proc_b.stdout + proc_b.stderr
    assert proc_b.returncode == 0, (
        f"Run B (resume, eval_points=4) failed (exit {proc_b.returncode}).\n"
        f"--- end of output ---\n{combined_b[-4000:]}"
    )

    final_numeric = {p.name for p in _numeric_ckpt_files(run_dir)}
    assert final_numeric == {"ckpt_32.pt", "ckpt_48.pt", "ckpt_64.pt"}, (
        f"measurement pointer not fast-forwarded: expected {{ckpt_32, ckpt_48, ckpt_64}}, got {sorted(final_numeric)}"
    )
    assert os.readlink(run_dir / "ckpt_last.pt") == "ckpt_64.pt"


def test_trainer_aborts_for_observed_role_before_model_build(tmp_path):
    """`data.role=vorlauf` carries an observation video: the trainer raises `MissingScorerError` right after
    the role resolution, before any backbone or weights are touched (CPU only)."""
    import torch

    from frozen_backbones.config import load_config
    from frozen_backbones.errors import MissingScorerError
    from frozen_backbones.train.loop import Trainer

    cfg, _run_id, run_dir = load_config(
        overlays=["backbone/dinov2_vits14_reg4_generic"],
        dotlist=[
            "data.role=vorlauf",
            "mlflow.enabled=false",
            f"paths.output_root={tmp_path}",
            "run.name=observe_abort",
            "run.zweck=abort test (test_resume.py)",
            "run.evidenz=evidence/test_resume",
            "run.id=observe_abort",
        ],
        persist=True,
    )
    with pytest.raises(MissingScorerError, match="not distributed"):
        Trainer(cfg, run_dir=run_dir, device=torch.device("cpu"))
