# Third-party software, methods and models

What this repository builds on, with licence and reference. The repository itself is Apache-2.0
(`LICENSE`); backbone weights and the PhaKIR data carry their own licences.


### Software

| Component | Used for | Licence | Reference |
|---|---|---|---|
| PyTorch 2.10 (from `nvcr.io/nvidia/pytorch:25.11-py3`) | training | BSD-3-Clause; the NGC image is subject to the NVIDIA Deep Learning Container Licence | Paszke et al., NeurIPS 2019 |
| [transformers](https://github.com/huggingface/transformers) 5.17.0 | Mask2Former building blocks in `src/frozen_backbones/models`: decoder layer, mask predictor, sine position embedding, loss and Hungarian matcher (`transformers.models.mask2former`) | Apache-2.0 | Wolf et al., EMNLP 2020 demos, [doi:10.18653/v1/2020.emnlp-demos.6](https://doi.org/10.18653/v1/2020.emnlp-demos.6) |
| [Mask2Former](https://github.com/facebookresearch/Mask2Former) | the original of those blocks; `src/frozen_backbones/eval/postprocess.py` follows its instance inference | MIT | Cheng et al., CVPR 2022, [arXiv:2112.01527](https://arxiv.org/abs/2112.01527) |
| [timm](https://github.com/huggingface/pytorch-image-models) 1.0.29 | ViT implementations; all checkpoints are mapped onto them (`src/frozen_backbones/fm/loaders`) | Apache-2.0 | Wightman 2019, [doi:10.5281/zenodo.4414861](https://doi.org/10.5281/zenodo.4414861) |
| safetensors, huggingface_hub | weight files and download | Apache-2.0 | |
| OmegaConf, Yamale, PyYAML | configuration and schema | BSD-3-Clause, MIT, MIT | |
| NumPy, SciPy, OpenCV (`opencv-python-headless`) | arrays, statistics, image I/O | BSD-3-Clause, BSD-3-Clause, Apache-2.0 | |
| mlflow (optional extra `tracking`) | run tracking | Apache-2.0 | |
| challengeR 1.0.5 (R 4.4.1) | consensus and bootstrap ranks in `results/tables/rank_stability.tex` and `results/figures/fig4_rangstabilitaet.pdf`; the R script is not part of this repository | GPL-2.0 | Wiesenfarth et al., Sci. Rep. 2021, [doi:10.1038/s41598-021-82017-6](https://doi.org/10.1038/s41598-021-82017-6) |

### Methods implemented here

| Method | Where | Reference |
|---|---|---|
| Mask2Former head and loss: masked attention, point-sampled mask loss, deep supervision | `src/frozen_backbones/models/head.py`, `criterion.py` | Cheng et al. 2022 (above); point sampling after Kirillov et al., PointRend, CVPR 2020, [doi:10.1109/CVPR42600.2020.00982](https://doi.org/10.1109/CVPR42600.2020.00982) |
| Bipartite (Hungarian) matching of queries to instances | `criterion.py` via `Mask2FormerLoss` | Carion et al., DETR, ECCV 2020, [doi:10.1007/978-3-030-58452-8_13](https://doi.org/10.1007/978-3-030-58452-8_13); Kuhn 1955, [doi:10.1002/nav.3800020109](https://doi.org/10.1002/nav.3800020109) |
| Dice loss | `criterion.py` | Milletari et al., 3DV 2016, [doi:10.1109/3DV.2016.79](https://doi.org/10.1109/3DV.2016.79) |
| Repeat-factor sampling | `src/frozen_backbones/data/sampler.py` | Gupta et al., LVIS, CVPR 2019, [doi:10.1109/CVPR.2019.00550](https://doi.org/10.1109/CVPR.2019.00550); Detectron2 semantics |
| AdamW, poly learning-rate schedule | `src/frozen_backbones/train/optim.py` | Loshchilov and Hutter, ICLR 2019, [arXiv:1711.05101](https://arxiv.org/abs/1711.05101); Chen et al., DeepLab, TPAMI 2018, [doi:10.1109/TPAMI.2017.2699184](https://doi.org/10.1109/TPAMI.2017.2699184) |
| Register tokens (overlays `*_reg4_*`) | `src/frozen_backbones/fm/` | Darcet et al., ICLR 2024, [arXiv:2309.16588](https://arxiv.org/abs/2309.16588) |
| Noise margin from seed replicates | `src/frozen_backbones/eval/statistik.py` | Bouthillier et al., MLSys 2021 |
| Exact video bootstrap over all 35 multisets | `src/frozen_backbones/eval/bootstrap.py` | Efron and Tibshirani 1993; Hesterberg, Am. Stat. 2015, [doi:10.1080/00031305.2015.1089789](https://doi.org/10.1080/00031305.2015.1089789) |
| Friedman test against a permutation null, Holm correction, Kendall's W | `statistik.py` | Friedman 1937, [doi:10.1080/01621459.1937.10503522](https://doi.org/10.1080/01621459.1937.10503522); Ernst, Stat. Sci. 2004; Holm, Scand. J. Stat. 1979; Kendall and Babington Smith 1939, [doi:10.1214/aoms/1177732186](https://doi.org/10.1214/aoms/1177732186) |
| Nemenyi critical difference, TOST (in the code, not reported in the paper) | `statistik.py` | Demšar, JMLR 2006; Schuirmann 1987, [doi:10.1007/BF01068419](https://doi.org/10.1007/BF01068419); Lakens 2017, [doi:10.1177/1948550617697177](https://doi.org/10.1177/1948550617697177) |
| Kendall's τ_b between companion validation and test set | `results/tables/companion.tex` | Kendall, Biometrika 1945, [doi:10.1093/biomet/33.3.239](https://doi.org/10.1093/biomet/33.3.239) |
| Percentiles with linear interpolation (NumPy default) | throughout | Hyndman and Fan, Am. Stat. 1996, [doi:10.1080/00031305.1996.10473566](https://doi.org/10.1080/00031305.1996.10473566) |

### Models and data

| Component | Used for | Source | Licence | Reference |
|---|---|---|---|---|
| MAE ViT-B/16 | backbone | [facebookresearch/mae](https://github.com/facebookresearch/mae) | CC-BY-NC-4.0 | He et al., CVPR 2022 |
| DINOv2 (ViT-B/14; S/B/L/g reg4) | backbones | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), HF `timm/*dinov2.lvd142m` | Apache-2.0 | Oquab et al., TMLR 2024 |
| DINOv3 (ViT-S/B/L/H+ 16) | backbones | [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3), HF `facebook/dinov3-*` | DINOv3 licence (gated) | Siméoni et al., TMLR 2026 |
| SurgeNetXL (DINOv2 and DINOv3 S/B/L) | surgical backbones | [rlpddejong/SurgeNetDINO](https://github.com/rlpddejong/SurgeNetDINO), HF `rlpddejong/SurgeNetXL_DINOv1-v3` | code MIT, weights CC-BY-NC-4.0 | Jaspers et al., Med. Image Anal. 2026, [doi:10.1016/j.media.2025.103873](https://doi.org/10.1016/j.media.2025.103873); de Jong et al., MIDL 2026 |
| EndoViT ViT-B/16 | surgical backbone | HF `egeozsoy/EndoViT` | Apache-2.0 | Batić et al., IJCARS 2024, [doi:10.1007/s11548-024-03091-5](https://doi.org/10.1007/s11548-024-03091-5) |
| GastroNet-5M DINOv2 ViT-B/14 | endoscopic backbone | Theta Vision Cortex (manual download) | CC-BY-NC-4.0 | Jong et al., Gastroenterology 2026, [doi:10.1053/j.gastro.2025.07.030](https://doi.org/10.1053/j.gastro.2025.07.030) |
| PhaKIR | dataset and evaluation pipeline | [Zenodo 10.5281/zenodo.15740620](https://doi.org/10.5281/zenodo.15740620) | CC BY-NC-SA 4.0 | Rückert et al., Med. Image Anal. 2026, [doi:10.1016/j.media.2026.103945](https://doi.org/10.1016/j.media.2026.103945) |

Checksums of the exact weight files used are in `weights/SHA256SUMS`; they match the files on the
sources above (DINOv3 verified with gated access, GastroNet-5M has no public reference file). Per-backbone
input normalisation and its provenance are in `conf/normalization/*.json` (`source`, `belegstatus`:
`belegt` = verified against the authors' code or model card, `plausibel, nicht belegt` = adopted from the
parent family without such evidence; this applies to SurgeNetXL and GastroNet).
