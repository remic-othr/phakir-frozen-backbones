"""BaselineBackbone: uniform 4-tap adapter over all foundation models in the registry.

- Submodule contract: `self.backbone` holds the raw FM (backbone LR multiplier via `build_param_groups`, which checks
  the dotted parameter name); `self.tap_norms`/`self.tap_proj` sit next to it and train at the full learning rate.
- Per tap: bilinear resize to `grid_hw`, channel-last LayerNorm, 1x1 projection to `d_model`.
- `taps` overrides `spec.tap_modules` (1-indexed blocks); the head stays identical, only the tapped block moves.
- Norm modules of the backbone stay in eval mode in both stages.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from frozen_backbones.fm.loaders.fb_vit_loader import build_fb_vit_backbone
from frozen_backbones.fm.loaders.hf_dinov3_loader import build_hf_dinov3_backbone
from frozen_backbones.fm.loaders.timm_loader import build_timm_backbone
from frozen_backbones.fm.normalization import NormalizationSpec, normalize
from frozen_backbones.fm.registry import BackboneSpec, resolve_taps_override, tap_modules_for


logger = logging.getLogger(__name__)

_PATCH_SIZE_BY_REGIME = {"patch14": 14, "patch16": 16}

# Modules whose class name contains "Norm" count as norm modules (timm ships its own variants).
_NORM_NAME_SUBSTRINGS = ("Norm",)


def _is_norm_module(module: nn.Module) -> bool:
    name = type(module).__name__
    return any(s in name for s in _NORM_NAME_SUBSTRINGS)


_REPO_ROOT = Path(__file__).resolve().parents[3]
_SUMS_FILE = _REPO_ROOT / "weights" / "SHA256SUMS"
_HASH_CHUNK = 1 << 20  # 1 MiB


def _file_sha256(path: Path) -> str:
    """Streaming SHA-256 of the file bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_sha256(relpath: str) -> str | None:
    """Digest listed in <repo>/weights/SHA256SUMS for the registry-relative weights path, if any."""
    if not _SUMS_FILE.is_file():
        return None
    with open(_SUMS_FILE, encoding="utf-8") as f:
        for line in f:
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[1].strip().lstrip("*") == relpath:
                return parts[0]
    return None


def verify_weights_sha256(weights_path: Path, relpath: str) -> tuple[str, str]:
    """Hash the weights file and compare it with weights/SHA256SUMS.

    Returns (digest, status), status in {"verified", "MISMATCH", "no entry in weights/SHA256SUMS", "file missing"}. A mismatch is
    logged as a warning; it does not abort.
    """
    if not weights_path.is_file():
        return "n/a", "file missing"
    digest = _file_sha256(weights_path)
    expected = _expected_sha256(relpath)
    if expected is None:
        return digest, "no entry in weights/SHA256SUMS"
    if expected.lower() != digest:
        logger.warning(
            "%s: SHA-256 %s differs from weights/SHA256SUMS (%s)", weights_path, digest, expected
        )
        return digest, "MISMATCH"
    return digest, "verified"


def build_backbone_module(
    spec: BackboneSpec,
    input_hw: tuple[int, int],
    weights_path: Path,
) -> nn.Module:
    if spec.loader == "timm":
        return build_timm_backbone(spec, input_hw, weights_path)
    elif spec.loader == "fb_vit":
        return build_fb_vit_backbone(spec, input_hw, weights_path)
    elif spec.loader == "hf_dinov3":
        return build_hf_dinov3_backbone(spec, input_hw, weights_path)
    raise ValueError(f"Unknown loader={spec.loader!r} in BackboneSpec {spec.key!r}")


class BaselineBackbone(nn.Module):
    def __init__(
        self,
        spec: BackboneSpec,
        norm_spec: NormalizationSpec,
        input_hw: tuple[int, int],
        grid_hw: tuple[int, int],
        d_model: int,
        weights_path: str | Path,
        taps: list[int] | None = None,
    ) -> None:
        """`taps`: optional `backbone.taps` override (1-indexed block numbers); None keeps `spec.tap_modules`.

        Length 1 is padded to all levels (one block feeds every level), length `len(spec.embed_dims)` is taken
        as is, anything else raises ValueError. `self.spec` then carries the effective `tap_modules`."""
        super().__init__()
        n_levels = len(spec.embed_dims)
        effective_taps = resolve_taps_override(taps, n_levels)
        if effective_taps is not None:
            spec = dataclasses.replace(spec, tap_modules=tap_modules_for(effective_taps))
        self.spec = spec
        self.norm_spec = norm_spec
        self.input_hw = tuple(input_hw)
        self.grid_hw = tuple(grid_hw)
        self.d_model = d_model
        self.weights_path = Path(weights_path)
        self._stage: str | None = None
        # 1-indexed block numbers derived from self.spec.tap_modules (default and override alike).
        self.taps_effektiv: list[int] = [
            int(name.rsplit(".", 1)[-1]) + 1 for name in self.spec.tap_modules
        ]

        self.backbone = build_backbone_module(spec, self.input_hw, self.weights_path)

        actual_prefix = getattr(self.backbone, "num_prefix_tokens", None)
        if spec.tap_kind == "tokens" and actual_prefix is not None:
            assert actual_prefix == spec.num_prefix_tokens, (
                f"[{spec.key}] registry says num_prefix_tokens={spec.num_prefix_tokens}, "
                f"but the instantiated model has num_prefix_tokens={actual_prefix}. "
                f"Do not guess; fix the registry entry."
            )

        self.tap_norms = nn.ModuleList(nn.LayerNorm(c) for c in spec.embed_dims)
        self.tap_proj = nn.ModuleList(nn.Conv2d(c, d_model, kernel_size=1) for c in spec.embed_dims)

        self._hook_handles = []
        self._hook_outputs: dict[str, torch.Tensor] = {}
        self._register_hooks()

        # Safe default: frozen after freeze("frozen").
        self.freeze("frozen")

    def _register_hooks(self) -> None:
        named = dict(self.backbone.named_modules())
        # dict.fromkeys dedupes repeated module names (backbone.taps=[N]) and keeps the order.
        for tap_name in dict.fromkeys(self.spec.tap_modules):
            if tap_name not in named:
                raise KeyError(
                    f"[{self.spec.key}] tap module {tap_name!r} does not exist in the instantiated backbone. "
                    f"Known modules (two levels deep): {[n for n in named if n.count('.') <= 1][:40]}"
                )
            module = named[tap_name]

            def _make_hook(name):
                def _hook(mod, inp, out):
                    self._hook_outputs[name] = out
                return _hook

            handle = module.register_forward_hook(_make_hook(tap_name))
            self._hook_handles.append(handle)

    def _pad_to_square(self, images: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        h, w = images.shape[-2], images.shape[-1]
        square = max(h, w)
        pad_bottom = square - h
        pad_right = square - w
        if pad_bottom == 0 and pad_right == 0:
            return images, (h, w)
        padded = F.pad(images, (0, pad_right, 0, pad_bottom), mode="replicate")
        return padded, (h, w)

    def _crop_to_valid(self, feat: torch.Tensor, real_hw: tuple[int, int], square: int) -> torch.Tensor:
        real_h, real_w = real_hw
        raw_h, raw_w = feat.shape[-2], feat.shape[-1]
        valid_h = round(raw_h * real_h / square)
        valid_w = round(raw_w * real_w / square)
        return feat[..., :valid_h, :valid_w]

    def forward(self, images_uint8: torch.Tensor) -> list[torch.Tensor]:
        """images_uint8: [B,3,H,W] with H,W == self.input_hw. Returns 4 tensors [B, d_model, gh, gw], (gh,gw) == self.grid_hw."""
        assert images_uint8.shape[-2:] == self.input_hw, (
            f"[{self.spec.key}] expected input resolution {self.input_hw}, "
            f"got {tuple(images_uint8.shape[-2:])}."
        )
        x = normalize(images_uint8, self.norm_spec)

        square = None
        real_hw = self.input_hw
        if self.spec.pad_to_square:
            x, real_hw = self._pad_to_square(x)
            square = x.shape[-1]  # H == W after padding

        self._hook_outputs.clear()
        self.backbone(x)

        taps: list[torch.Tensor] = []
        patch_size = _PATCH_SIZE_BY_REGIME[self.spec.patch_regime]
        # Divisibility guard: input.regime and spec.patch_regime are independent namespaces; a mismatch would
        # silently floor-divide the token grid and hand the head a wrong but internally consistent grid.
        assert real_hw[0] % patch_size == 0 and real_hw[1] % patch_size == 0, (
            f"[{self.spec.key}] input_hw={real_hw} is not divisible by patch_size={patch_size} "
            f"(spec.patch_regime={self.spec.patch_regime!r}). The config's input.regime does not "
            f"fit this backbone; check the overlay."
        )
        native_gh = real_hw[0] // patch_size
        native_gw = real_hw[1] // patch_size

        for i, tap_name in enumerate(self.spec.tap_modules):
            raw = self._hook_outputs[tap_name]

            if self.spec.tap_kind == "tokens":
                b, n, c = raw.shape
                patches = raw[:, self.spec.num_prefix_tokens :, :]
                assert patches.shape[1] == native_gh * native_gw, (
                    f"[{self.spec.key}] tap {tap_name}: {patches.shape[1]} patch tokens, "
                    f"expected {native_gh}x{native_gw}={native_gh * native_gw} "
                    f"(num_prefix_tokens={self.spec.num_prefix_tokens})."
                )
                feat = patches.transpose(1, 2).reshape(b, c, native_gh, native_gw)
            elif self.spec.tap_kind == "nhwc":
                feat = raw.permute(0, 3, 1, 2).contiguous()
            elif self.spec.tap_kind == "nchw":
                feat = raw
            else:  # pragma: no cover
                raise ValueError(f"Unknown tap_kind={self.spec.tap_kind!r}")

            if self.spec.pad_to_square:
                feat = self._crop_to_valid(feat, real_hw, square)

            # Order is part of the contract: bilinear resize to grid_hw FIRST, then channel-last LayerNorm, then the
            # 1x1 projection. Averaging already normalized vectors in the resize would systematically lower their
            # norm; this matters because the native token grid differs from grid_hw for most backbones
            # (e.g. 41x73 at 574x1022 -> 36x64).
            if feat.shape[-2:] != self.grid_hw:
                feat = F.interpolate(feat, size=self.grid_hw, mode="bilinear", align_corners=False)

            feat = feat.permute(0, 2, 3, 1)  # NCHW -> NHWC for the channel-last LayerNorm
            feat = self.tap_norms[i](feat)
            feat = feat.permute(0, 3, 1, 2)  # back to NCHW for the 1x1 conv

            feat = self.tap_proj[i](feat)
            taps.append(feat)

        assert len(taps) == 4
        return taps

    def freeze(self, stage: str) -> None:
        """stage: 'frozen'. Sets requires_grad=False on all of self.backbone.

        `tap_norms`/`tap_proj` are untouched and always trainable.
        """
        if stage != "frozen":
            raise ValueError(f"Unknown stage={stage!r} (allowed: 'frozen')")
        self._stage = stage
        for p in self.backbone.parameters():
            p.requires_grad = False

    def norm_modules(self) -> list[nn.Module]:
        """All norm modules under self.backbone; they stay in eval mode (see train())."""
        return [m for m in self.backbone.modules() if _is_norm_module(m)]

    def train(self, mode: bool = True) -> BaselineBackbone:
        super().train(mode)
        for m in self.norm_modules():
            m.eval()
        return self

    def describe(self) -> list[str]:
        lines = [f"backbone.key={self.spec.key} loader={self.spec.loader} family={self.spec.family}"]
        digest, status = verify_weights_sha256(self.weights_path, self.spec.weights)
        lines.append(f"backbone.weights={self.weights_path} sha256={digest} ({status})")
        lines.append(self.norm_spec.log_line())
        lines.append(
            f"backbone.taps={self.spec.tap_modules} tap_kind={self.spec.tap_kind} "
            f"embed_dims={self.spec.embed_dims} -> all on grid_hw={self.grid_hw}, d_model={self.d_model}"
        )
        # 1-indexed block numbers, from spread_taps(depth) or the backbone.taps override.
        lines.append(f"backbone.taps_effektiv={self.taps_effektiv}")
        n_backbone = sum(p.numel() for p in self.backbone.parameters())
        n_tap = sum(p.numel() for p in self.tap_norms.parameters()) + sum(
            p.numel() for p in self.tap_proj.parameters()
        )
        lines.append(f"backbone.n_params_backbone={n_backbone} n_params_tap_adapter={n_tap}")
        if self.spec.pad_to_square:
            lines.append(
                f"backbone.pad_to_square=True input_hw={self.input_hw} -> "
                f"square {max(self.input_hw)}x{max(self.input_hw)}, cropped back afterwards"
            )
        return lines
