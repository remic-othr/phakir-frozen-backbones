"""Parameter groups, manifest, PolyLR, gradient clipping."""

from __future__ import annotations

import json

import pytest


torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from frozen_backbones.train.optim import (  # noqa: E402
    PolyLR,
    build_optimizer,
    build_param_groups,
    build_scheduler,
    clip_gradients,
    write_manifest,
)
from tests_support import load_full_cfg  # noqa: E402


LR = 1.0e-4
WD = 0.05
WD_NORM_EMBED = 0.0


class _DummyBackboneInner(nn.Module):
    """Submodule `backbone` with LayerNorm + Linear + Embedding."""

    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.linear = nn.Linear(d, d)
        self.embed = nn.Embedding(4, d)


class _Head(nn.Module):
    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.linear = nn.Linear(d, d)


class _ToyModel(nn.Module):
    def __init__(self, d: int = 8) -> None:
        super().__init__()
        self.backbone = _DummyBackboneInner(d)
        self.head = _Head(d)
        self.frozen_linear = nn.Linear(d, d)
        self.frozen_linear.weight.requires_grad_(False)
        self.frozen_linear.bias.requires_grad_(False)


def _manifest_by_name(manifest):
    return {entry["name"]: entry for entry in manifest}


def test_norm_and_embedding_get_zero_weight_decay():
    model = _ToyModel()
    _, manifest = build_param_groups(model, LR, WD, WD_NORM_EMBED)
    by_name = _manifest_by_name(manifest)

    zero_wd_expected = {
        "backbone.norm.weight",
        "backbone.norm.bias",  # Norm-Modul UND bias-Regel greifen beide
        "backbone.embed.weight",
        "head.norm.weight",
        "head.norm.bias",
    }
    for name in zero_wd_expected:
        assert by_name[name]["weight_decay"] == pytest.approx(WD_NORM_EMBED), name
        assert by_name[name]["zero_wd"] is True

    assert by_name["backbone.linear.weight"]["weight_decay"] == pytest.approx(WD)

    # Bias-Regel gilt auch außerhalb von Norm/Embedding/Backbone.
    assert by_name["head.linear.bias"]["weight_decay"] == pytest.approx(WD_NORM_EMBED)
    assert by_name["head.linear.weight"]["weight_decay"] == pytest.approx(WD)
    assert by_name["head.linear.weight"]["lr"] == pytest.approx(LR)


def test_frozen_parameters_are_excluded():
    model = _ToyModel()
    _, manifest = build_param_groups(model, LR, WD, WD_NORM_EMBED)
    names = {entry["name"] for entry in manifest}
    assert "frozen_linear.weight" not in names
    assert "frozen_linear.bias" not in names

    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert sum(entry["numel"] for entry in manifest) == total_trainable


def test_groups_partition_all_trainable_parameters_exactly_once():
    model = _ToyModel()
    groups, manifest = build_param_groups(model, LR, WD, WD_NORM_EMBED)
    group_param_ids = {id(p) for g in groups for p in g["params"]}
    manifest_names = {entry["name"] for entry in manifest}
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    assert manifest_names == trainable_names
    assert len(group_param_ids) == len(trainable_names)


def test_write_manifest_round_trips(tmp_path):
    model = _ToyModel()
    _, manifest = build_param_groups(model, LR, WD, WD_NORM_EMBED)
    out_path = tmp_path / "run" / "param_group_manifest.json"
    write_manifest(manifest, out_path)

    assert out_path.exists()
    reloaded = json.loads(out_path.read_text())
    assert reloaded == manifest


def test_build_optimizer_preserves_per_group_values():
    cfg = load_full_cfg()
    model = _ToyModel()
    groups, _ = build_param_groups(
        model, cfg.optim.lr, cfg.optim.weight_decay, cfg.optim.wd_norm_embed
    )
    optimizer = build_optimizer(groups, cfg.optim)

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.defaults["betas"] == tuple(cfg.optim.betas)

    lrs = {round(g["lr"], 12) for g in optimizer.param_groups}
    assert round(cfg.optim.lr, 12) in lrs
    assert len(lrs) == 1


def test_poly_lr_three_reference_points():
    model = _ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    total_steps = 100
    power = 0.9
    scheduler = PolyLR(optimizer, total_steps=total_steps, power=power)

    def _lr_after(n_steps):
        opt = torch.optim.SGD(model.parameters(), lr=1.0)
        sched = PolyLR(opt, total_steps=total_steps, power=power)
        for _ in range(n_steps):
            opt.step()
            sched.step()
        return opt.param_groups[0]["lr"]

    assert _lr_after(0) == pytest.approx(1.0)
    assert _lr_after(50) == pytest.approx((1.0 - 0.5) ** power, rel=1e-6)
    assert _lr_after(100) == pytest.approx(0.0, abs=1e-9)
    del scheduler


def test_clip_gradients_rejects_unimplemented_scope():
    model = _ToyModel()
    with pytest.raises(NotImplementedError):
        clip_gradients(model, max_norm=0.01, clip_scope="per_group")


def test_build_scheduler_rejects_non_poly_schedule():
    cfg = load_full_cfg()
    from omegaconf import OmegaConf

    model = _ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    bad_optim = OmegaConf.merge(cfg.optim, {"schedule": "cosine"})
    with pytest.raises(NotImplementedError):
        build_scheduler(optimizer, bad_optim, total_steps=100)


def test_build_scheduler_rejects_nonzero_warmup():
    cfg = load_full_cfg()
    from omegaconf import OmegaConf

    model = _ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    bad_optim = OmegaConf.merge(cfg.optim, {"warmup_images": 1000})
    with pytest.raises(NotImplementedError):
        build_scheduler(optimizer, bad_optim, total_steps=100)


def test_build_scheduler_accepts_recipe():
    cfg = load_full_cfg()
    model = _ToyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = build_scheduler(optimizer, cfg.optim, total_steps=100)
    assert isinstance(scheduler, PolyLR)


def test_clip_gradients_enforces_global_norm_across_all_params():
    model = _ToyModel()
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 10.0)

    total_norm_before = torch.norm(
        torch.stack([torch.norm(p.grad) for p in model.parameters() if p.requires_grad])
    )
    assert total_norm_before > 0.01

    clip_gradients(model, max_norm=0.01, clip_scope="full_model")

    total_norm_after = torch.norm(
        torch.stack([torch.norm(p.grad) for p in model.parameters() if p.requires_grad])
    )
    assert total_norm_after <= 0.01 + 1e-6
