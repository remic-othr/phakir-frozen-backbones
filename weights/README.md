# Weights

No weights are distributed here. `scripts/download_weights.py` fetches them from the original
sources into the registry layout; `SHA256SUMS` lists the checksums of the files used.

```
python scripts/download_weights.py --dest /workspace/foundation_models --verify
```

EndoViT is read from a second root (`fm_weights`), the other keys from `foundation_models`.
Backbone licences apply to the weights, not to this repository.

| Key | Source | Licence | Notes |
|---|---|---|---|
| `mae_vitb16` | dl.fbaipublicfiles.com/mae | CC-BY-NC-4.0 | |
| `endovit` | HF `egeozsoy/EndoViT` | Apache-2.0 | `fm_weights` root |
| `dinov2_vitb14_generic` | dl.fbaipublicfiles.com/dinov2 | Apache-2.0 | no registers |
| `dinov2_vits14_reg4_generic` | HF `timm/vit_small_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | |
| `dinov2_vitb14_reg4_generic` | HF `timm/vit_base_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | |
| `dinov2_vitl14_reg4_generic` | HF `timm/vit_large_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | |
| `dinov2_vitg14_reg4_generic` | HF `timm/vit_giant_patch14_reg4_dinov2.lvd142m` | Apache-2.0 | planned, not run |
| `dinov3_vits16_generic` | HF `facebook/dinov3-vits16-pretrain-lvd1689m` | DINOv3 licence | gated, `HF_TOKEN`; sha256 verified against the Hugging Face file |
| `dinov3_vitb16_generic` | HF `facebook/dinov3-vitb16-pretrain-lvd1689m` | DINOv3 licence | gated, `HF_TOKEN`; sha256 verified against the Hugging Face file |
| `dinov3_vitl16_generic` | HF `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 licence | gated, `HF_TOKEN`; sha256 verified against the Hugging Face file |
| `dinov3_vith16plus_generic` | HF `facebook/dinov3-vith16plus-pretrain-lvd1689m` | DINOv3 licence | gated, `HF_TOKEN`; sha256 verified against the Hugging Face file; planned, not run |
| `dinov2_vits14_surgenetxl` | HF `rlpddejong/SurgeNetXL_DINOv1-v3` | CC-BY-NC-4.0 | |
| `dinov2_vitb14_surgenetxl` | HF `rlpddejong/SurgeNetXL_DINOv1-v3` | CC-BY-NC-4.0 | |
| `dinov2_vitl14_surgenetxl` | HF `rlpddejong/SurgeNetXL_DINOv1-v3` | CC-BY-NC-4.0 | |
| `dinov3_vits16_surgenetxl` | HF `rlpddejong/SurgeNetXL_DINOv1-v3` | CC-BY-NC-4.0 | |
| `dinov3_vitb16_surgenetxl` | HF `rlpddejong/SurgeNetXL_DINOv1-v3` | CC-BY-NC-4.0 | |
| `dinov3_vitl16_surgenetxl` | HF `rlpddejong/SurgeNetXL_DINOv1-v3` | CC-BY-NC-4.0 | |
| `gastronet5m_dinov2_vitb14` | Theta Vision Cortex (manual) | CC-BY-NC-4.0 | manual download (Theta Vision Cortex); checksum listed |

DINOv3 weights are gated: accept the licence on each model page and export `HF_TOKEN`.
Built with DINOv3.
