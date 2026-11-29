"""Backbone registry: one entry per foundation model of the benchmark (18 SSL image ViTs, all `tap_kind="tokens"`).

Tap modules are checked against the instantiated models (`tests/test_backbone_grid.py`). Layer-tap rule, see
`spread_taps()`: depth 12 and 24 follow the DPT/DINOv2 convention (ViT-B {3,6,9,12}, ViT-L {5,12,18,24}, 1-indexed),
other depths (32, 40) spread evenly over four points. The `nchw`/`nhwc` tap extraction and `pad_to_square` in
`backbone.py` are family-neutral and currently unused.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


LoaderKind = Literal["timm", "fb_vit", "hf_dinov3"]
PatchRegime = Literal["patch14", "patch16"]
Family = Literal["vit"]
TapKind = Literal["tokens", "nchw", "nhwc"]


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    loader: LoaderKind
    weights: str  # path relative to paths.foundation_models or paths.fm_weights_legacy
    timm_arch: str | None  # None only for generic fallback cases (currently none)
    patch_regime: PatchRegime
    family: Family
    tap_modules: list[str]  # exactly 4 module names for forward hooks
    tap_kind: TapKind
    num_prefix_tokens: int  # expected value, asserted against model.num_prefix_tokens
    embed_dims: list[int]  # channels per tap, exactly 4 values
    notes: str
    pad_to_square: bool = False  # currently used by no entry
    weights_root: Literal["foundation_models", "fm_weights_legacy"] = "foundation_models"


def spread_taps(depth: int) -> list[int]:
    """Four 1-indexed block numbers for the layer taps; the last one is the last block.

    Depth 12 and 24 keep the DPT/DINOv2 convention ({3,6,9,12} and {5,12,18,24}, not an even spread); other depths
    (32, 40) spread evenly: depth//4, 2*depth//4, 3*depth//4, depth.
    """
    if depth == 12:
        return [3, 6, 9, 12]
    if depth == 24:
        return [5, 12, 18, 24]
    if depth <= 0 or depth % 4 != 0:
        raise ValueError(
            f"spread_taps: depth={depth} is neither 12 nor 24 nor divisible by 4; "
            f"no rule defined, do not guess."
        )
    step = depth // 4
    return [step, 2 * step, 3 * step, depth]


def tap_modules_for(taps: list[int]) -> list[str]:
    """1-indexed block numbers -> 0-indexed `blocks.{i-1}` module names (the only place that knows this convention)."""
    return [f"blocks.{i - 1}" for i in taps]


def _tap_modules(depth: int) -> list[str]:
    """`spread_taps()` as 0-indexed `blocks.{i-1}` module names."""
    return tap_modules_for(spread_taps(depth))


def resolve_taps_override(taps: list[int] | None, n_levels: int) -> list[int] | None:
    """Normalize `backbone.taps` to exactly `n_levels` 1-indexed block numbers.

    None -> None (keep the spec's `tap_modules`). Length 1 is padded to `n_levels` (`[6] -> [6,6,6,6]`): one block
    feeds every level, so the single-tap head stays architecturally identical to the uniform case and the sweep
    compares depths, not head architectures. Length `n_levels` is taken as is; any other length raises ValueError.
    """
    if taps is None:
        return None
    n = len(taps)
    if n == 1:
        return list(taps) * n_levels
    if n == n_levels:
        return list(taps)
    raise ValueError(
        f"backbone.taps={list(taps)!r} has length {n}; allowed are exactly 1 (padded to "
        f"{n_levels} levels) or {n_levels} (taken as is)."
    )


REGISTRY: dict[str, BackboneSpec] = {
    "dinov2_vitb14_generic": BackboneSpec(
        key="dinov2_vitb14_generic",
        loader="timm",
        weights="dinov2_vitb14_generic/dinov2_vitb14_pretrain.pth",
        timm_arch="vit_base_patch14_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=1,  # CLS only, no registers
        embed_dims=[768, 768, 768, 768],
        notes="Meta DINOv2 ViT-B/14, no registers; fb-native .pth, loads strictly through timm's DINOv2 conversion.",
    ),
    "mae_vitb16": BackboneSpec(
        key="mae_vitb16",
        loader="timm",
        weights="mae_vitb16/mae_pretrain_vit_base.pth",
        timm_arch="vit_base_patch16_224",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=1,
        embed_dims=[768, 768, 768, 768],
        notes="MAE ViT-B/16 (ImageNet-1k); checkpoint wrapped under 'model', decoder_*/mask_token dropped.",
    ),
    "endovit": BackboneSpec(
        key="endovit",
        loader="timm",
        weights="endovit/pytorch_model.bin",
        timm_arch="vit_base_patch16_224",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=1,
        embed_dims=[768, 768, 768, 768],
        notes="EndoViT ViT-B/16 (MAE on Endo700k, Batic et al.); weights under paths.fm_weights_legacy; args.mean/std are the normalization source.",
        weights_root="fm_weights_legacy",
    ),
    "dinov2_vits14_surgenetxl": BackboneSpec(
        key="dinov2_vits14_surgenetxl",
        loader="timm",
        weights="surgenetxl_dino_family/DINOv2_ViTs14_size336_SurgeNetXL.pth",
        timm_arch="vit_small_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=5,  # CLS + 4 registers
        embed_dims=[384, 384, 384, 384],
        notes="SurgeNetXL continuation of DINOv2 ViT-S/14+reg4; dino_head.* dropped; timm's DINOv2 conversion moves the cls row of pos_embed into cls_token.",
    ),
    "dinov2_vitb14_surgenetxl": BackboneSpec(
        key="dinov2_vitb14_surgenetxl",
        loader="timm",
        weights="surgenetxl_dino_family/DINOv2_ViTb14_size336_SurgeNetXL.pth",
        timm_arch="vit_base_patch14_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=1,  # no registers (confirmed on the state dict)
        embed_dims=[768, 768, 768, 768],
        notes="SurgeNetXL continuation of DINOv2 ViT-B/14, no registers (register use differs within the series).",
    ),
    "dinov2_vitl14_surgenetxl": BackboneSpec(
        key="dinov2_vitl14_surgenetxl",
        loader="timm",
        weights="surgenetxl_dino_family/DINOv2_ViTl14_size336_SurgeNetXL.pth",
        timm_arch="vit_large_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(24),
        tap_kind="tokens",
        num_prefix_tokens=5,  # CLS + 4 registers
        embed_dims=[1024, 1024, 1024, 1024],
        notes="SurgeNetXL continuation of DINOv2 ViT-L/14+reg4 (24 blocks); dino_head.*/ibot_head.* dropped.",
    ),
    "dinov3_vitb16_surgenetxl": BackboneSpec(
        key="dinov3_vitb16_surgenetxl",
        loader="fb_vit",
        weights="surgenetxl_dino_family/DINOv3_ViTb16_size336_SurgeNetXL.pth",
        timm_arch="vit_base_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=1,  # CLS only, no storage_tokens key in the checkpoint
        embed_dims=[768, 768, 768, 768],
        notes="SurgeNetXL continuation of DINOv3 ViT-B/16 (RoPE, no pos_embed); fused qkv.bias without storage_tokens, converted in fb_vit_loader.py; rope_embed keys dropped.",
    ),
    "dinov2_vits14_reg4_generic": BackboneSpec(
        key="dinov2_vits14_reg4_generic",
        loader="timm",
        weights="dinov2_reg4_generic/vits14/model.safetensors",
        timm_arch="vit_small_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=5,  # CLS + 4 registers
        embed_dims=[384, 384, 384, 384],
        notes="DINOv2 ViT-S/14+reg4 (LVD-142M, timm/...lvd142m, Apache-2.0); timm-native safetensors, 175 keys, nothing to drop.",
    ),
    "dinov2_vitb14_reg4_generic": BackboneSpec(
        key="dinov2_vitb14_reg4_generic",
        loader="timm",
        weights="dinov2_reg4_generic/vitb14/model.safetensors",
        timm_arch="vit_base_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=5,
        embed_dims=[768, 768, 768, 768],
        notes="DINOv2 ViT-B/14+reg4 (LVD-142M); register counterpart of the register-free B/14 entries.",
    ),
    "dinov2_vitl14_reg4_generic": BackboneSpec(
        key="dinov2_vitl14_reg4_generic",
        loader="timm",
        weights="dinov2_reg4_generic/vitl14/model.safetensors",
        timm_arch="vit_large_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(24),
        tap_kind="tokens",
        num_prefix_tokens=5,
        embed_dims=[1024, 1024, 1024, 1024],
        notes="DINOv2 ViT-L/14+reg4 (LVD-142M, 24 blocks); timm-layout checkpoint, the transformers serialisation is incompatible.",
    ),
    "dinov2_vitg14_reg4_generic": BackboneSpec(
        key="dinov2_vitg14_reg4_generic",
        loader="timm",
        weights="dinov2_reg4_generic/vitg14/model.safetensors",
        timm_arch="vit_giant_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(40),
        tap_kind="tokens",
        num_prefix_tokens=5,
        embed_dims=[1536, 1536, 1536, 1536],
        notes="DINOv2 ViT-g/14+reg4 (LVD-142M, 40 blocks, 1.14B params); standard GELU MLP; taps {10,20,30,40} via spread_taps().",
    ),
    "gastronet5m_dinov2_vitb14": BackboneSpec(
        key="gastronet5m_dinov2_vitb14",
        loader="timm",
        weights="gastronet5m_dinov2_vitb14/VITB_GastroNet-5M_DINOv2.pth",
        timm_arch="vit_base_patch14_reg4_dinov2",
        patch_regime="patch14",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=5,  # CLS + 4 registers (register_tokens in the checkpoint)
        embed_dims=[768, 768, 768, 768],
        notes="GastroNet-5M DINOv2 ViT-B/14+reg4 (endoscopic domain); fb-native .pth, top-level 'teacher', backbone. prefix stripped, dino_head.* dropped; pos_embed native at 336 px (24x24+CLS), so img_size=336 at construction; normalization not documented upstream.",
    ),
    "dinov3_vits16_surgenetxl": BackboneSpec(
        key="dinov3_vits16_surgenetxl",
        loader="fb_vit",
        weights="surgenetxl_dino_family/DINOv3_ViTs16_size336_SurgeNetXL.pth",
        timm_arch="vit_small_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=1,  # CLS only, like the B/16 sibling
        embed_dims=[384, 384, 384, 384],
        notes="SurgeNetXL continuation of DINOv3 ViT-S/16; same checkpoint layout as the B/16 entry, loaded by fb_vit_loader.",
    ),
    "dinov3_vitl16_surgenetxl": BackboneSpec(
        key="dinov3_vitl16_surgenetxl",
        loader="fb_vit",
        weights="surgenetxl_dino_family/DINOv3_ViTl16_size336_SurgeNetXL.pth",
        timm_arch="vit_large_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(24),
        tap_kind="tokens",
        num_prefix_tokens=1,
        embed_dims=[1024, 1024, 1024, 1024],
        notes="SurgeNetXL continuation of DINOv3 ViT-L/16 (24 blocks); same checkpoint layout as B/16.",
    ),
    "dinov3_vits16_generic": BackboneSpec(
        key="dinov3_vits16_generic",
        loader="hf_dinov3",
        weights="dinov3_generic/vits16/model.safetensors",
        timm_arch="vit_small_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=5,  # CLS + 4 registers (embeddings.register_tokens in the checkpoint)
        embed_dims=[384, 384, 384, 384],
        notes="DINOv3 ViT-S/16 (LVD-1689M family); HF-transformers safetensors (211 keys), converted by hf_dinov3_loader.py onto timm Eva; gated on Hugging Face (accept the licence, set HF_TOKEN).",
    ),
    "dinov3_vitb16_generic": BackboneSpec(
        key="dinov3_vitb16_generic",
        loader="hf_dinov3",
        weights="dinov3_generic/vitb16/model.safetensors",
        timm_arch="vit_base_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(12),
        tap_kind="tokens",
        num_prefix_tokens=5,
        embed_dims=[768, 768, 768, 768],
        notes="DINOv3 ViT-B/16 (LVD-1689M family); same format as S/16 (211 keys); gated on Hugging Face (accept the licence, set HF_TOKEN).",
    ),
    "dinov3_vitl16_generic": BackboneSpec(
        key="dinov3_vitl16_generic",
        loader="hf_dinov3",
        weights="dinov3_generic/vitl16/model.safetensors",
        timm_arch="vit_large_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(24),
        tap_kind="tokens",
        num_prefix_tokens=5,
        embed_dims=[1024, 1024, 1024, 1024],
        notes="DINOv3 ViT-L/16 (24 blocks); gated on Hugging Face (accept the licence, set HF_TOKEN); source HF facebook/dinov3-vitl16-pretrain-lvd1689m, safetensors.",
    ),
    "dinov3_vith16plus_generic": BackboneSpec(
        key="dinov3_vith16plus_generic",
        loader="hf_dinov3",
        weights="dinov3_generic/vith16plus/model.safetensors",
        timm_arch="vit_huge_plus_patch16_dinov3",
        patch_regime="patch16",
        family="vit",
        tap_modules=_tap_modules(32),
        tap_kind="tokens",
        num_prefix_tokens=5,
        embed_dims=[1280, 1280, 1280, 1280],
        notes="DINOv3 ViT-H+/16 (32 blocks, 840.6M params); the only gated-MLP (SwiGLU) variant: gate_proj -> fc1_g, up_proj -> fc1_x, down_proj -> fc2; taps {8,16,24,32}.",
    ),
}


def get(key: str) -> BackboneSpec:
    try:
        return REGISTRY[key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown backbone key {key!r}. Known: {sorted(REGISTRY)}"
        ) from exc
