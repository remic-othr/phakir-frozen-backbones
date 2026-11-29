"""Write predictions of a trained run in the PhaKIR PNG layout (inference only, no metrics).

    python -m frozen_backbones.eval.export_predictions --run-dir <dir> --out <dir>
        [--checkpoint <pt>] [--video <id>]... [--max-frames N] [--set key=value ...]

Output: `<out>/instrument_segmentation/<team>/<Video_XX>/<Video_XX>_Masks/0/frame_<id>.png`, RGB-coded
single-label PNGs at `eval.resolution`. The team name is `eval.export.team_name`.

Without `--video` the test videos of the run's role are exported. Their frame lists are withheld in the
public manifest for the hidden videos (role `final_hidden`); name public videos with `--video` instead.
The checkpoint defaults to the last `ckpt_<seen_images>.pt` and must be the final training state. Scoring
the PNGs needs the evaluation pipeline of the PhaKIR organisers (see `frozen_backbones.eval.scoring`).
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from frozen_backbones.data.dataset import _read_rgb
from frozen_backbones.data.index import build_index
from frozen_backbones.data.splits import (
    Manifest,
    ManifestError,
    assert_integrity,
    frames_for,
    load_manifest,
)
from frozen_backbones.data.splits import roles as compute_roles
from frozen_backbones.eval.postprocess import (
    build_palette_from_model_ids,
    filter_by_score,
    instances_from_outputs,
    merge_to_phakir_png,
    write_official_layout,
)
from frozen_backbones.models.model import BaselineModel
from frozen_backbones.train.loop import _build_backbone, load_checkpoint


logger = logging.getLogger(__name__)

_MODULE_DIR = Path(__file__).resolve().parents[3]
_DEFAULTS_PATH = _MODULE_DIR / "conf" / "defaults.yaml"
_SCHEMA_PATH = _MODULE_DIR / "conf" / "schema.yaml"

_SUBDIR = "0"

# Videos excluded from every role (part of the SurgeNetXL pretraining corpus).
_HEIDELBERG_VIDEOS = frozenset({"video_11", "video_12"})


class ExportError(Exception):
    """Guard or configuration error of the export."""


def load_merged_config(resolved_config_path: Path, dotlist: Sequence[str] | None = None) -> DictConfig:
    """defaults.yaml, then the run's `resolved_config.yaml`, then `--set`; validated against the schema.

    Defaults come first so that keys introduced after the run was made still have a value."""
    from frozen_backbones import config_common

    if not resolved_config_path.is_file():
        raise ExportError(f"resolved_config.yaml not found: {resolved_config_path}")

    cfg = OmegaConf.load(_DEFAULTS_PATH)
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.load(resolved_config_path))
    if dotlist:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(dotlist)))
    OmegaConf.resolve(cfg)
    config_common.validate_config_against_schema(cfg, schema_path=str(_SCHEMA_PATH), mode="hard")
    return cfg


def default_checkpoint(run_dir: Path) -> Path:
    """Last `ckpt_<seen_images>.pt` (numeric order); a regular `ckpt_last.pt` is the fallback."""
    run_dir = Path(run_dir)
    ckpts = [p for p in run_dir.glob("ckpt_*.pt") if p.stem.split("_", 1)[-1].isdigit()]
    if ckpts:
        return max(ckpts, key=lambda p: int(p.stem.split("_", 1)[1]))
    last = run_dir / "ckpt_last.pt"
    if last.is_file() and not last.is_symlink():
        return last
    raise ExportError(f"no ckpt_<seen_images>.pt and no regular ckpt_last.pt under {run_dir}")


def _subsample_frames(frames: list[tuple[str, str]], n: int) -> list[tuple[str, str]]:
    """`n` evenly spread frames over the time-sorted list (first and last included)."""
    if n >= len(frames):
        return frames
    ordered = sorted(frames, key=lambda vf: vf[1])
    idx = np.unique(np.round(np.linspace(0, len(ordered) - 1, n)).astype(int))
    return [ordered[i] for i in idx]


def _display_video(video: str) -> str:
    """`video_07` -> `Video_07`."""
    prefix, _, num = video.partition("_")
    if prefix != "video" or not num:
        raise ExportError(f"video id not in the expected format 'video_NN': {video!r}")
    return f"Video_{num}"


def _frame_number(frame_id: str) -> str:
    """`frame_000000` -> `000000`."""
    return frame_id.removeprefix("frame_")


def _select_videos(manifest: Manifest, cfg: DictConfig, requested: Sequence[str]) -> list[str]:
    """Videos to export; Heidelberg videos are refused. Frame lists of private videos are withheld (`frames_for`)."""
    role_videos = compute_roles(manifest, cfg.data.role, cfg.data.fold)
    videos = list(requested) if requested else list(role_videos.test)
    if not videos:
        raise ExportError(f"data.role={cfg.data.role!r} has no test videos; name videos with --video.")
    hit = _HEIDELBERG_VIDEOS & (set(videos) | set(role_videos.test))
    if hit:
        raise ExportError(
            f"Heidelberg video(s) {sorted(hit)}: video_11/video_12 belong to the SurgeNetXL pretraining "
            "corpus and are allowed in no role."
        )
    for video in videos:
        entry = manifest.raw["videos"].get(video)
        if entry is None:
            raise ExportError(f"Video {video!r} is not in the manifest.")
    return videos


def _predict_png(
    cfg: DictConfig,
    model: BaselineModel,
    image: np.ndarray,
    device: torch.device,
    palette: dict[int, tuple[int, int]],
    train_hw: tuple[int, int],
    out_hw: tuple[int, int],
) -> np.ndarray:
    """One RGB image -> PhaKIR single-label PNG array (H, W, 3) at `out_hw`."""
    resized = cv2.resize(image, (train_hw[1], train_hw[0]), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).unsqueeze(0).to(device)
    use_bf16 = device.type == "cuda" and cfg.optim.precision == "bf16"
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext():
        class_logits, mask_logits = model.predict(tensor)
    instances = instances_from_outputs(
        class_logits[0],
        mask_logits[0],
        top_k=cfg.eval.top_k,
        out_hw=out_hw,
        chunk=cfg.eval.upsample_chunk,
        upsample_dtype=cfg.eval.upsample_dtype,
        num_classes=cfg.head.num_classes,
    )
    return merge_to_phakir_png(
        filter_by_score(instances, cfg.eval.get("merge_score_min")), out_hw=out_hw, palette=palette
    )


def export_predictions(
    run_dir: Path,
    out_root: Path,
    checkpoint: Path | None = None,
    videos: Sequence[str] = (),
    max_frames: int | None = None,
    dotlist: Sequence[str] | None = None,
) -> dict:
    """Write the prediction PNGs of `videos` (default: test videos of the role) to `out_root`.

    Nothing is written to `run_dir`. Raises `ExportError` or `ManifestError` on guard violations."""
    run_dir = Path(run_dir)
    out_root = Path(out_root)
    cfg = load_merged_config(run_dir / "resolved_config.yaml", ["mlflow.enabled=false", *(dotlist or [])])
    logging.getLogger("frozen_backbones").setLevel(cfg.logging.level)

    manifest = load_manifest(cfg.paths.split_manifest, cfg.paths.split_checksums)
    assert_integrity(manifest)
    selected = _select_videos(manifest, cfg, videos)

    team = str(OmegaConf.select(cfg, "eval.export.team_name", default="baseline"))
    checkpoint_path = Path(checkpoint) if checkpoint is not None else default_checkpoint(run_dir)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = BaselineModel(_build_backbone(cfg, device), cfg.head, cfg.loss).to(device)
    seen_images = load_checkpoint(checkpoint_path, model, optimizer=None, map_location=device)
    if int(seen_images) < int(cfg.budget.seen_images):
        raise ExportError(
            f"Checkpoint {checkpoint_path.name} has seen_images={seen_images} < budget "
            f"{int(cfg.budget.seen_images)}: not the final training state."
        )
    model.eval()

    palette = build_palette_from_model_ids()
    train_hw = tuple(getattr(cfg.input.resolution, cfg.input.regime))
    out_hw = tuple(cfg.eval.resolution)
    n_per_video: dict[str, int] = {}
    for video in selected:
        display = _display_video(video)
        video_dir = out_root / "instrument_segmentation" / team / display
        if video_dir.exists() and any(video_dir.rglob("*.png")):
            raise ExportError(f"{video_dir} already holds PNGs; choose an empty --out.")
        frames = frames_for(manifest, [video])
        if max_frames is not None:
            frames = _subsample_frames(frames, int(max_frames))
            logger.warning("%s: partial export of %d frames (--max-frames)", display, len(frames))
        records = build_index(cfg.paths.data_root, frames)
        for record in records:
            image = _read_rgb(record.image_path)
            rgb = _predict_png(cfg, model, image, device, palette, train_hw, out_hw)
            write_official_layout(
                [(display, _frame_number(record.frame_id), rgb)], out_root, team=team, subdir=_SUBDIR
            )
        n_per_video[display] = len(records)
        logger.info("Export %s: %d masks", display, len(records))
    return {
        "checkpoint": str(checkpoint_path),
        "seen_images": int(seen_images),
        "videos": n_per_video,
        "team_name": team,
    }


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Run directory of a finished training run.")
    parser.add_argument("--out", required=True, help="Output root for the PNG layout.")
    parser.add_argument("--checkpoint", default=None, help="Default: the last ckpt_*.pt in the run directory.")
    parser.add_argument("--video", action="append", default=[], help="Public video id (repeatable).")
    parser.add_argument("--max-frames", type=int, default=None, help="Export only N evenly spread frames per video.")
    parser.add_argument(
        "--set", dest="dotlist", action="append", default=[], help="Config override key=value (repeatable)."
    )
    return parser.parse_args(list(argv))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        result = export_predictions(
            Path(args.run_dir),
            Path(args.out),
            checkpoint=Path(args.checkpoint) if args.checkpoint else None,
            videos=args.video,
            max_frames=args.max_frames,
            dotlist=args.dotlist,
        )
    except ExportError as exc:
        logger.error("ABORT: %s", exc)
        return 1
    except ManifestError as exc:
        logger.error("ABORT: %s. Name public videos with --video.", exc)
        return 1
    except Exception:
        logger.exception("Export failed.")
        return 1
    logger.info("exported: %s", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
