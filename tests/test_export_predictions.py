"""`export_predictions`: synthetic checkpoint and two synthetic frames -> PhaKIR PNG layout (CPU)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from omegaconf import OmegaConf

from frozen_backbones.annotations.masks import PHAKIR_COLOR_TO_CLASS
from frozen_backbones.data.splits import ManifestError, frames_for
from frozen_backbones.eval import export_predictions as ep
from frozen_backbones.models.model import BaselineModel
from frozen_backbones.tests_support import load_full_cfg, make_dummy_backbone
from frozen_backbones.train.loop import save_checkpoint
from frozen_backbones.train.optim import build_optimizer, build_param_groups


_VIDEO = "video_13"
_OUT_HW = (72, 128)
_SEEN = 16


@pytest.fixture
def run_setup(tmp_path, monkeypatch, manifest):
    """Run dir with a synthetic final checkpoint, a data root with two frames of video_13 and `--set` overrides."""
    cfg = load_full_cfg()
    model = BaselineModel(make_dummy_backbone(d_model=cfg.head.d_model), cfg.head, cfg.loss)
    groups, _ = build_param_groups(model, lr=1.0e-4, weight_decay=0.05, wd_norm_embed=0.0, backbone_lr_mult=0.1)
    optimizer = build_optimizer(groups, cfg.optim)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "resolved_config.yaml").write_text(OmegaConf.to_yaml(OmegaConf.create({})), encoding="utf-8")
    save_checkpoint(run_dir / f"ckpt_{_SEEN}.pt", model, optimizer, seen_images=_SEEN, stage="frozen")

    frames = ep._subsample_frames(frames_for(manifest, [_VIDEO]), 2)
    data_root = tmp_path / "data"
    (data_root / _VIDEO / "masks").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for _video, frame_id in frames:
        img = rng.integers(0, 255, size=(60, 100, 3), dtype=np.uint8)
        cv2.imwrite(str(data_root / _VIDEO / f"{frame_id}.png"), img)
        cv2.imwrite(str(data_root / _VIDEO / "masks" / f"{frame_id}.png"), np.zeros((60, 100, 3), np.uint8))

    monkeypatch.setattr(ep, "_build_backbone", lambda _cfg, _device: make_dummy_backbone(d_model=cfg.head.d_model))
    overrides = [
        f"paths.data_root={data_root}",
        f"budget.seen_images={_SEEN}",
        f"eval.resolution=[{_OUT_HW[0]},{_OUT_HW[1]}]",
        "eval.top_k=10",
    ]
    return run_dir, frames, overrides


def test_export_writes_png_layout_with_palette_colors(tmp_path, run_setup):
    run_dir, frames, overrides = run_setup
    out = tmp_path / "pred"

    result = ep.export_predictions(run_dir, out, videos=[_VIDEO], max_frames=2, dotlist=overrides)

    team = result["team_name"]
    mask_dir = out / "instrument_segmentation" / team / "Video_13" / "Video_13_Masks" / "0"
    pngs = sorted(mask_dir.glob("*.png"))
    assert [p.name for p in pngs] == sorted(f"frame_{fid.removeprefix('frame_')}.png" for _v, fid in frames)
    assert result["videos"] == {"Video_13": 2}
    assert result["seen_images"] == _SEEN

    palette = {(0, 0), *PHAKIR_COLOR_TO_CLASS.keys()}
    for png in pngs:
        rgb = cv2.cvtColor(cv2.imread(str(png), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        assert rgb.shape == (*_OUT_HW, 3)
        assert rgb.dtype == np.uint8
        assert {(int(r), int(g)) for r, g in rgb[..., :2].reshape(-1, 2)} <= palette


def test_export_cli_returns_zero_and_refuses_nonempty_out(tmp_path, run_setup):
    run_dir, _frames, overrides = run_setup
    out = tmp_path / "pred"
    argv = ["--run-dir", str(run_dir), "--out", str(out), "--video", _VIDEO, "--max-frames", "2"]
    for kv in overrides:
        argv += ["--set", kv]
    assert ep.main(argv) == 0
    assert ep.main(argv) == 1


def test_export_refuses_heidelberg_video(tmp_path, run_setup):
    run_dir, _frames, overrides = run_setup
    with pytest.raises(ep.ExportError, match="Heidelberg"):
        ep.export_predictions(run_dir, tmp_path / "pred", videos=["video_11"], dotlist=overrides)


def test_export_without_video_for_final_hidden_is_withheld(tmp_path, run_setup):
    run_dir, _frames, overrides = run_setup
    with pytest.raises(ManifestError, match="withheld"):
        ep.export_predictions(run_dir, tmp_path / "pred", dotlist=[*overrides, "data.role=final_hidden"])


def test_export_refuses_checkpoint_before_budget_end(tmp_path, run_setup):
    run_dir, _frames, overrides = run_setup
    with pytest.raises(ep.ExportError, match="not the final training state"):
        ep.export_predictions(
            run_dir, tmp_path / "pred", videos=[_VIDEO], max_frames=2,
            dotlist=[*overrides, f"budget.seen_images={_SEEN * 2}"],
        )


def test_default_checkpoint_picks_numerically_last(tmp_path):
    for name in ("ckpt_9.pt", "ckpt_10.pt"):
        (tmp_path / name).write_bytes(b"x")
    assert ep.default_checkpoint(tmp_path).name == "ckpt_10.pt"
