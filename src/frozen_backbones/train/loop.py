"""Training loop: budget in seen images, checkpoints at the measurement points.

Wires existing code only (data, fm, models, optim, mlflow_util). The metric layer is not part of this
repository: roles with observation videos abort with `MissingScorerError`; `final_hidden` and `companion`
train without evaluation and write their checkpoints at the measurement points.
"""

from __future__ import annotations

import logging
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from frozen_backbones.data.augment import ScaleJitterCrop
from frozen_backbones.data.dataset import PhaKIRInstanceDataset, collate
from frozen_backbones.data.index import build_index
from frozen_backbones.data.sampler import (
    RepeatFactorSampler,
    build_class_sets,
    class_sets_cache_key,
    repeat_factors,
)
from frozen_backbones.data.splits import assert_integrity, frames_for, load_manifest, roles
from frozen_backbones.errors import OBSERVE_ROLE_MESSAGE, MissingScorerError
from frozen_backbones.fm.backbone import BaselineBackbone
from frozen_backbones.fm.normalization import load_normalization
from frozen_backbones.fm.registry import get as registry_get
from frozen_backbones.models.criterion import BaselineCriterion
from frozen_backbones.models.model import BaselineModel
from frozen_backbones.train import mlflow_util
from frozen_backbones.train.optim import (
    build_optimizer,
    build_param_groups,
    build_scheduler,
    clip_gradients,
    write_manifest,
)


logger = logging.getLogger(__name__)


def _resolve_weights_path(cfg, spec) -> Path:
    root = cfg.paths.foundation_models if spec.weights_root == "foundation_models" else cfg.paths.fm_weights_legacy
    return Path(root) / spec.weights


def _build_backbone(cfg, device: torch.device) -> BaselineBackbone:
    spec = registry_get(cfg.backbone.key)
    norm_spec = load_normalization(cfg.paths.normalization_dir, cfg.backbone.key)
    train_hw = tuple(getattr(cfg.input.resolution, cfg.input.regime))
    grid_hw = tuple(cfg.input.grid)
    weights_path = _resolve_weights_path(cfg, spec)
    # cfg.backbone.taps is null or a ListConfig; convert to a plain list before it is applied to spec.tap_modules.
    taps = list(cfg.backbone.taps) if cfg.backbone.taps is not None else None

    bb = BaselineBackbone(
        spec=spec,
        norm_spec=norm_spec,
        input_hw=train_hw,
        grid_hw=grid_hw,
        d_model=cfg.backbone.d_model,
        weights_path=weights_path,
        taps=taps,
    )

    if cfg.backbone.stage != "frozen":
        raise ValueError(f"[loop] unknown backbone.stage={cfg.backbone.stage!r}")
    bb.freeze("frozen")

    return bb.to(device)


def _color_jitter_dict(cfg_augment) -> dict | None:
    if cfg_augment.color_jitter is None:
        return None
    from omegaconf import OmegaConf

    return OmegaConf.to_container(cfg_augment.color_jitter, resolve=True)


def _cv2_single_thread_worker_init(worker_id: int) -> None:
    """DataLoader `worker_init_fn`: one OpenCV thread per worker.

    Without it every worker spawns a pool over all visible CPUs (256 here), which was ~1.7x slower."""
    import cv2

    cv2.setNumThreads(1)


def _configure_hardware(cfg) -> None:
    """Set global torch backend switches from `cfg.hardware.*`."""
    torch.backends.cudnn.benchmark = bool(cfg.hardware.cudnn_benchmark)
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg.hardware.tf32)
    torch.backends.cudnn.allow_tf32 = bool(cfg.hardware.tf32)
    logger.info(
        "hardware: cudnn.benchmark=%s tf32=%s compile_head=%s",
        cfg.hardware.cudnn_benchmark, cfg.hardware.tf32, cfg.hardware.compile_head,
    )


def _unwrap_compiled(module: torch.nn.Module) -> torch.nn.Module:
    """Return the uncompiled module; `torch.compile` hides it under `_orig_mod`, which would prefix checkpoint keys."""
    return getattr(module, "_orig_mod", module)


def _update_ckpt_last(written_path: Path) -> None:
    """Point `ckpt_last.pt` at `written_path` via a relative symlink, replaced atomically with `os.replace`."""
    run_dir = written_path.parent
    last_path = run_dir / "ckpt_last.pt"
    tmp_link = run_dir / "ckpt_last.pt.tmp"
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(written_path.name)
    os.replace(tmp_link, last_path)


def save_checkpoint(
    path,
    model: BaselineModel,
    optimizer: torch.optim.Optimizer,
    seen_images: int,
    stage: str,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> None:
    """Write head, tap norms/projections, optimizer, scheduler and RNG state.

    The frozen backbone is not stored. The write is atomic (`.tmp` + `os.replace`) and refreshes
    `ckpt_last.pt`. RNG state covers torch (CPU and CUDA), numpy legacy and `random`, not the
    per-object generators of augmentation and sampler (see `RepeatFactorSampler`).
    """
    ckpt = {
        "seen_images": seen_images,
        "backbone_stage": stage,
        "decoder": _unwrap_compiled(model.decoder).state_dict(),
        "mask_feature_builder": model.mask_feature_builder.state_dict(),
        "tap_norms": model.encoder.tap_norms.state_dict(),
        "tap_proj": model.encoder.tap_proj.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    if scheduler is not None:
        ckpt["scheduler"] = scheduler.state_dict()
    ckpt["rng"] = {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": _numpy_state_to_safe(np.random.get_state()),
        "python": random.getstate(),
    }

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(ckpt, tmp_path)
    os.replace(tmp_path, path)
    _update_ckpt_last(path)


def _read_checkpoint(path, map_location="cpu") -> dict:
    return torch.load(Path(path), map_location=map_location)


def _numpy_state_to_safe(state: tuple) -> dict:
    """Convert `np.random.get_state()` to plain Python types.

    A raw ndarray in the checkpoint would fail `torch.load` under the default `weights_only=True`."""
    name, keys, pos, has_gauss, cached_gaussian = state
    return {
        "name": name,
        "keys": keys.tolist(),
        "pos": int(pos),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def _safe_to_numpy_state(d: dict) -> tuple:
    """Inverse of `_numpy_state_to_safe`."""
    return (
        d["name"],
        np.array(d["keys"], dtype=np.uint32),
        d["pos"],
        d["has_gauss"],
        d["cached_gaussian"],
    )


def _apply_checkpoint(
    ckpt: dict,
    model: BaselineModel,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    restore_rng: bool = False,
) -> int:
    """Apply an already loaded checkpoint dict (core of `load_checkpoint`), avoiding a second read of the file."""
    _unwrap_compiled(model.decoder).load_state_dict(ckpt["decoder"])
    model.mask_feature_builder.load_state_dict(ckpt["mask_feature_builder"])
    model.encoder.tap_norms.load_state_dict(ckpt["tap_norms"])
    model.encoder.tap_proj.load_state_dict(ckpt["tap_proj"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if restore_rng and ckpt.get("rng") is not None:
        rng = ckpt["rng"]
        if rng.get("torch_cpu") is not None:
            torch.set_rng_state(rng["torch_cpu"])
        if rng.get("torch_cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["torch_cuda"])
        if rng.get("numpy") is not None:
            np.random.set_state(_safe_to_numpy_state(rng["numpy"]))
        if rng.get("python") is not None:
            random.setstate(rng["python"])
    return int(ckpt["seen_images"])


def load_checkpoint(
    path,
    model: BaselineModel,
    optimizer: torch.optim.Optimizer | None = None,
    map_location="cpu",
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    restore_rng: bool = False,
) -> int:
    """Inverse of `save_checkpoint`; returns `seen_images`.

    `scheduler` and `restore_rng` are optional; inference-only callers omit them."""
    ckpt = _read_checkpoint(path, map_location=map_location)
    return _apply_checkpoint(
        ckpt, model, optimizer=optimizer, scheduler=scheduler, restore_rng=restore_rng
    )


def find_resume_checkpoint(run_dir) -> Path | None:
    """`ckpt_last.pt` if present, else the numerically newest `ckpt_<seen_images>.pt` in `run_dir`, else None.

    Ordering is numeric, not alphabetic; `*.pt.tmp` leftovers never match."""
    run_dir = Path(run_dir)
    last_path = run_dir / "ckpt_last.pt"
    if last_path.is_file():
        return last_path

    candidates: list[tuple[int, Path]] = []
    for p in run_dir.glob("ckpt_*.pt"):
        stem_tail = p.stem.split("_", 1)[-1]
        if stem_tail.isdigit():
            candidates.append((int(stem_tail), p))
    if not candidates:
        return None
    candidates.sort(key=lambda t: t[0])
    return candidates[-1][1]


class Trainer:
    def __init__(self, cfg, run_dir: Path, device: torch.device) -> None:
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = device
        self.run_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(cfg.run.seed)
        np.random.seed(cfg.run.seed)

        _configure_hardware(cfg)

        self.manifest = load_manifest(cfg.paths.split_manifest, cfg.paths.split_checksums)
        assert_integrity(self.manifest)
        self.roles = roles(self.manifest, cfg.data.role, cfg.data.fold)
        if self.roles.observe:
            raise MissingScorerError(OBSERVE_ROLE_MESSAGE)

        self.train_hw = tuple(getattr(cfg.input.resolution, cfg.input.regime))
        self.grid_hw = tuple(cfg.input.grid)

        # Resume: peek at seen_images now (the sampler needs it); the dict is applied once model,
        # optimizer and scheduler exist, without reading the file twice.
        self._resume_ckpt: dict | None = None
        self._resume_ckpt_path: Path | None = None
        self._resume_seen_images = 0
        if cfg.run.resume == "auto":
            ckpt_path = find_resume_checkpoint(self.run_dir)
            if ckpt_path is not None:
                self._resume_ckpt = _read_checkpoint(ckpt_path, map_location="cpu")
                self._resume_ckpt_path = ckpt_path
                self._resume_seen_images = int(self._resume_ckpt["seen_images"])
                logger.info(
                    "RESUME von %s (seen_images=%d)", ckpt_path.name, self._resume_seen_images
                )
            else:
                logger.info(
                    "run.resume=auto but no checkpoint found in %s; starting at 0.",
                    self.run_dir,
                )

        train_frames = frames_for(self.manifest, self.roles.train)
        if cfg.data.debug_frames is not None:
            train_frames = train_frames[: int(cfg.data.debug_frames)]
        self._build_train_pipeline(train_frames, resume_from_index=self._resume_seen_images)

        self.backbone = _build_backbone(cfg, device)
        self.model = BaselineModel(self.backbone, cfg.head, cfg.loss).to(device)
        self.criterion = BaselineCriterion(
            cfg.loss, num_classes=cfg.head.num_classes, deep_supervision=cfg.head.deep_supervision
        ).to(device)

        if cfg.hardware.compile_head:
            # checkpoints unwrap `_orig_mod` independently of this switch.
            self.model.decoder = torch.compile(self.model.decoder)

        groups, param_manifest = build_param_groups(
            self.model,
            lr=cfg.optim.lr,
            weight_decay=cfg.optim.weight_decay,
            wd_norm_embed=cfg.optim.wd_norm_embed,
            backbone_lr_mult=cfg.optim.backbone_lr_mult,
        )
        write_manifest(param_manifest, self.run_dir / "param_groups.json")
        self.optimizer = build_optimizer(groups, cfg.optim)

        self.total_steps = max(int(cfg.budget.seen_images) // int(cfg.budget.batch_size), 1)
        self.scheduler = build_scheduler(self.optimizer, cfg.optim, total_steps=self.total_steps)

        # Resume, part 2: apply the checkpoint dict read above.
        if self._resume_ckpt is not None:
            _apply_checkpoint(
                self._resume_ckpt,
                self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                restore_rng=True,
            )
            logger.info(
                "Resume applied: model/optimizer/scheduler/RNG restored from %s.",
                self._resume_ckpt_path,
            )
            self._resume_ckpt = None  # release memory

        self.loss_history: list[tuple[int, float]] = []

        self._log_startup()

    def _build_train_pipeline(
        self, frames: list[tuple[str, str]], resume_from_index: int = 0
    ) -> None:
        """Build `train_dataset`, `sampler` and `loader` from an explicit frame list.

        `resume_from_index` is forwarded to `RepeatFactorSampler` (0 = fresh start). Taking the list as
        a parameter lets tests redirect training to hand-picked frames."""
        cfg = self.cfg
        records = build_index(cfg.paths.data_root, frames)

        augment_rng = np.random.default_rng(cfg.run.seed)
        augment = ScaleJitterCrop(
            train_res=self.train_hw,
            scale_range=tuple(cfg.augment.scale_range),
            hflip_p=cfg.augment.hflip_p,
            rng=augment_rng,
            color_jitter=_color_jitter_dict(cfg.augment),
        )
        self.train_dataset = PhaKIRInstanceDataset(
            records,
            train_res=self.train_hw,
            augment=augment,
            decoding="corrected",
            evaluated_classes=list(cfg.data.evaluated_classes),
        )

        # Content-addressed class-set cache shared across runs (keyed on frames and decoding).
        cache_key = class_sets_cache_key(records, decoding="corrected")
        cache_dir = Path(cfg.paths.cache_dir)
        class_sets = build_class_sets(
            records,
            cache_path=cache_dir / f"class_sets_{cache_key}.json",
            num_workers=cfg.data.num_workers,
        )
        factors = repeat_factors(class_sets, cfg.sampler.rfs_t)
        sampler_rng = np.random.default_rng(cfg.run.seed)
        self.sampler = RepeatFactorSampler(
            factors, rng=sampler_rng, seed=cfg.run.seed, resume_from_index=resume_from_index
        )

        self.loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=cfg.budget.batch_size,
            sampler=self.sampler,
            num_workers=cfg.data.num_workers,
            collate_fn=collate,
            pin_memory=cfg.data.pin_memory,
            persistent_workers=cfg.data.num_workers > 0,
            worker_init_fn=(
                _cv2_single_thread_worker_init
                if cfg.data.num_workers > 0 and cfg.data.cv2_single_thread_workers
                else None
            ),
        )

    def _log_startup(self) -> None:
        commit = os.environ.get("GIT_COMMIT", "unknown")
        if commit == "unknown":
            logger.warning(
                "GIT_COMMIT not set; this run cannot be traced to a commit."
            )
        logger.info("git_commit=%s", commit)
        for line in self.backbone.describe():
            logger.info(line)
        if self.device.type == "cuda":
            logger.info(
                "cuda_device=%s name=%s", self.device, torch.cuda.get_device_name(self.device)
            )
        logger.info(
            "budget.seen_images=%d batch_size=%d total_steps=%d eval_points=%d",
            self.cfg.budget.seen_images,
            self.cfg.budget.batch_size,
            self.total_steps,
            self.cfg.budget.eval_points,
        )
        logger.info("data.role=%s train_videos=%s observe_videos=%s", self.cfg.data.role, self.roles.train, self.roles.observe)

    def _autocast(self):
        if self.device.type == "cuda" and self.cfg.optim.precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def run(self) -> None:
        cfg = self.cfg
        eval_points = int(cfg.budget.eval_points)
        thresholds = [
            round(k * cfg.budget.seen_images / eval_points) for k in range(1, eval_points + 1)
        ]
        # Points must be multiples of the batch size; otherwise checkpoint names miss the eval
        # thresholds and rotation/resume would misclassify them.
        _bs = int(cfg.budget.batch_size)
        for _t in thresholds:
            if int(_t) % _bs != 0:
                raise RuntimeError(
                    f"Measurement point {_t} is not a multiple of budget.batch_size={_bs}; "
                    "checkpoint names would miss the measurement points (rotation/resume)."
                )
        if cfg.budget.checkpoint_every_images and int(cfg.budget.checkpoint_every_images) % _bs != 0:
            raise RuntimeError(
                f"budget.checkpoint_every_images={cfg.budget.checkpoint_every_images} is not a "
                f"multiple of budget.batch_size={_bs}."
            )
        # Resume start (0 on a fresh run): skip thresholds already passed so no point is evaluated twice.
        seen_images = self._resume_seen_images
        pointer = 0
        while pointer < len(thresholds) and seen_images >= thresholds[pointer]:
            pointer += 1

        if seen_images >= cfg.budget.seen_images:
            # Checkpoint at/after the budget end: training had already finished, nothing to do.
            logger.info(
                "Resume: seen_images=%d >= budget.seen_images=%d, training already finished.",
                seen_images, cfg.budget.seen_images,
            )
            return

        checkpoint_every_images = cfg.budget.checkpoint_every_images
        eval_thresholds_set = set(thresholds)
        next_intra_ckpt: int | None = None
        if checkpoint_every_images:
            next_intra_ckpt = (
                (seen_images // int(checkpoint_every_images)) + 1
            ) * int(checkpoint_every_images)
        # Rebuild the rotation list from run_dir: only non-eval-point checkpoints rotate, eval-point ones stay.
        self._intra_ckpt_paths: list[Path] = sorted(
            (
                p
                for p in self.run_dir.glob("ckpt_*.pt")
                if p.stem.split("_", 1)[-1].isdigit()
                and (
                    int(p.stem.split("_", 1)[1]) not in eval_thresholds_set
                    # measurement checkpoints rotate too, only the final state stays
                    or int(p.stem.split("_", 1)[1]) < int(cfg.budget.seen_images)
                )
            ),
            key=lambda p: int(p.stem.split("_", 1)[1]),
        )
        zu_loeschen = self._intra_ckpt_paths[:-2] if len(self._intra_ckpt_paths) > 2 else []
        if zu_loeschen:
            logger.info(
                "Resume rotation: removing %d older rotatable checkpoints (%s ... %s); "
                "the final state is kept.",
                len(zu_loeschen), zu_loeschen[0].name, zu_loeschen[-1].name,
            )
        while len(self._intra_ckpt_paths) > 2:
            old = self._intra_ckpt_paths.pop(0)
            try:
                old.unlink()
            except FileNotFoundError:
                pass

        # Append to the existing MLflow run when resuming (mlflow_run_id present; absent if MLflow was disabled).
        mlflow_run_id_path = self.run_dir / "mlflow_run_id"
        resume_mlflow_run_id: str | None = None
        if self._resume_ckpt_path is not None and mlflow_run_id_path.is_file():
            text = mlflow_run_id_path.read_text(encoding="utf-8").strip()
            resume_mlflow_run_id = text or None

        if resume_mlflow_run_id is not None:
            mlflow_ctx = mlflow_util.resume_run(
                cfg, resume_mlflow_run_id, resumed_from=self._resume_ckpt_path.name
            )
        else:
            mlflow_ctx = mlflow_util.start_run(cfg, run_id=self.run_dir.name)

        with mlflow_ctx as mlflow_run:
            if resume_mlflow_run_id is None:
                # Persist the MLflow run id: one run spans training and final evaluation (None if MLflow is disabled).
                if mlflow_run is not None:
                    (self.run_dir / "mlflow_run_id").write_text(mlflow_run.info.run_id, encoding="utf-8")
                mlflow_util.log_params_flat(cfg)
                # backbone.taps_effektiv is not a config leaf; log it from the instantiated backbone.
                mlflow_util.log_extra_params({"backbone.taps_effektiv": self.backbone.taps_effektiv})
            else:
                # The run already carries these params; logging again would conflict (e.g. run.resume changed).
                logger.info(
                    "Resume: attaching to existing MLflow run %s.", resume_mlflow_run_id
                )

            window_images = 0
            window_loss_sum = 0.0
            window_steps = 0
            window_t0 = time.perf_counter()

            self.model.train()
            data_iter = iter(self.loader)

            while seen_images < cfg.budget.seen_images:
                batch = next(data_iter)
                images = batch["image"].to(self.device, non_blocking=True)
                masks = [m.to(self.device) for m in batch["masks"]]
                labels = [l.to(self.device) for l in batch["labels"]]

                with self._autocast():
                    outputs = self.model(images)
                    loss, loss_parts = self.criterion(outputs, masks, labels)

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm = clip_gradients(self.model, cfg.optim.clip_grad_norm, cfg.optim.clip_scope)
                self.optimizer.step()
                self.scheduler.step()

                batch_n = images.shape[0]
                seen_images += batch_n
                window_images += batch_n
                window_loss_sum += float(loss.detach().cpu())
                window_steps += 1

                if window_images >= cfg.logging.log_every_images:
                    elapsed = max(time.perf_counter() - window_t0, 1e-9)
                    imgs_per_sec = window_images / elapsed
                    mean_loss = window_loss_sum / max(window_steps, 1)
                    lrs = sorted({g["lr"] for g in self.optimizer.param_groups})
                    logger.info(
                        "seen=%d/%d loss=%.4f loss_parts=%s grad_norm=%.4f lr=%s img/s=%.1f",
                        seen_images,
                        cfg.budget.seen_images,
                        mean_loss,
                        {k: round(v, 4) for k, v in loss_parts.items()},
                        float(grad_norm),
                        lrs,
                        imgs_per_sec,
                    )
                    mlflow_util.log_metrics(
                        {"train_loss": mean_loss, "img_per_sec": imgs_per_sec, "grad_norm": float(grad_norm)},
                        step=seen_images,
                    )
                    self.loss_history.append((seen_images, mean_loss))
                    window_images = 0
                    window_loss_sum = 0.0
                    window_steps = 0
                    window_t0 = time.perf_counter()

                # Intermediate checkpoints (`budget.checkpoint_every_images`), independent of the eval cadence;
                # skipped when they coincide with an eval threshold (that checkpoint is permanent).
                if checkpoint_every_images:
                    while seen_images >= next_intra_ckpt:
                        if next_intra_ckpt not in eval_thresholds_set:
                            self._write_intra_checkpoint(seen_images)
                        next_intra_ckpt += int(checkpoint_every_images)

                while pointer < len(thresholds) and seen_images >= thresholds[pointer]:
                    self._eval_point(seen_images)
                    pointer += 1

    def _write_intra_checkpoint(self, seen_images: int) -> None:
        """Write an intermediate checkpoint; only the newest two are kept."""
        ckpt_path = self.run_dir / f"ckpt_{seen_images}.pt"
        save_checkpoint(
            ckpt_path, self.model, self.optimizer, seen_images, self.cfg.backbone.stage,
            scheduler=self.scheduler,
        )
        logger.info("Intermediate checkpoint written: %s", ckpt_path)
        self._intra_ckpt_paths.append(ckpt_path)
        while len(self._intra_ckpt_paths) > 2:
            old = self._intra_ckpt_paths.pop(0)
            try:
                old.unlink()
            except FileNotFoundError:
                pass

    def _eval_point(self, seen_images: int) -> None:
        """Measurement point: write the checkpoint. The final state stays, earlier ones rotate (newest two)."""
        if self.cfg.eval.checkpoint_every_eval:
            if seen_images >= int(self.cfg.budget.seen_images):
                ckpt_path = self.run_dir / f"ckpt_{seen_images}.pt"
                save_checkpoint(
                    ckpt_path, self.model, self.optimizer, seen_images, self.cfg.backbone.stage,
                    scheduler=self.scheduler,
                )
                logger.info("checkpoint written: %s", ckpt_path)
            else:
                self._write_intra_checkpoint(seen_images)

        self.model.train()
