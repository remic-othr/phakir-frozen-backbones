# Does Surgical Pretraining Help a Frozen Backbone?

**A Grid of Sixteen Vision Backbones for Instrument Instance Segmentation on PhaKIR**
Leonard Klausmann, Tobias Rückert, Christoph Palm. Regensburg Medical Image Computing (ReMIC) and
Regensburg Center of Health Sciences and Technology (RCHST), OTH Regensburg; AKTORmed Robotic
Surgery, Neutraubling.
Submitted to MIDL 2027 (under review).

Sixteen frozen self-supervised ViT backbones (MAE, DINOv2, DINOv3; generic and surgical
pretraining) are trained with the same Mask2Former head, the same budget and three seeds each,
and scored by the PhaKIR challenge pipeline on four hidden test videos. This repository contains
the training and prediction-export code, the configuration of every run, the split manifest, the
reference statistics and the figures and tables of the paper. It does not contain the test data,
the scoring pipeline or trained weights.

![DSC against HD95 for the sixteen frozen backbones and the nine PhaKIR 2024 teams on the four test videos](results/figures/figS1_trails.png)

## Contents

| Path | What it holds |
|---|---|
| `src/frozen_backbones/` | training, prediction export, reference statistics |
| `conf/` | `defaults.yaml` with schema, one overlay per backbone, per-backbone input normalisation, the campaign plan `kampagne.yaml` |
| `docs/study_design.md` | grid, contrasts, noise margin and decision rule of the study |
| `splits/` | split manifest with checksums (`splits/PROVENANCE.md`) |
| `results/` | figures and tables of the paper as PDF, plus per-video and companion-fold tables (`results/README.md`) |
| `weights/` | sources and SHA-256 checksums of the sixteen backbone checkpoints |
| `scripts/` | weight download |
| `docker/` | container with pinned framework versions |
| `tests/` | unit and integration tests |

Not released: the hidden PhaKIR test videos and masks, our test-set predictions, the metric layer
of the organisers' evaluation pipeline, the learning rate chosen per backbone, and the trained
heads. All scoring, on the test set and on public videos during the search, was done with the
organisers' pipeline (Rückert et al., [doi:10.1016/j.media.2026.103945](https://doi.org/10.1016/j.media.2026.103945)).
Code that would need the metric layer raises `MissingScorerError` and says what is missing.
Trained heads can be retrained from the public videos with the configurations here.

## Installation

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU, for tests
pip install -e .[dev]                                                             # Python >= 3.12
docker build -t phakir-frozen-backbones -f docker/Dockerfile .                    # GPU runs
```

Commands run from the repository root. Defaults expect the public PhaKIR videos at
`/workspace/data/organized/PhaKIR/public` and the backbone weights at
`/workspace/foundation_models`; runs are written to `outputs/`. These are keys under `paths:` in
`conf/defaults.yaml` and can be overridden with `--set paths.<key>=<value>`.

## Data

PhaKIR is archived on Zenodo ([doi:10.5281/zenodo.15740620](https://doi.org/10.5281/zenodo.15740620),
CC BY-NC-SA 4.0); access to the public videos is granted on request by the organisers. Expected
layout: `<root>/<video>/<frame>.png` and `<root>/<video>/masks/<frame>.png`.

Training uses Video_01 to Video_05, Video_07 and Video_13. Video_07 is the inner validation video
of the learning-rate search and returns to the training set for the final runs. Video_11 (public)
and Video_12 (hidden) are HeiChole recordings that appear in a pretraining corpus and are excluded
from every role (`splits/PROVENANCE.md`). The test set is the hidden Video_06, 08, 09 and 14.

## Weights

```bash
python scripts/download_weights.py --dest /workspace/foundation_models --verify
```

Sources, licences and checksums are listed in [`weights/README.md`](weights/README.md) and
`weights/SHA256SUMS`. DINOv3 weights are gated on Hugging Face (`HF_TOKEN`); GastroNet-B has to be
obtained manually. Built with DINOv3.

## Study design

[`docs/study_design.md`](docs/study_design.md) states the grid, the seven contrasts with their
declared confounds, the noise margin δ and the decision rule. The fixed protocol:

- Input 576×1024 pixels for patch-16 and 574×1022 for patch-14 backbones, so every backbone sees
  the same image (`input.regime`); all token grids are resampled to 36×64 for the head.
- The backbone is frozen; the head reads four blocks through a LayerNorm and a 1×1 projection,
  followed by a Mask2Former decoder with 100 queries (`head:` in `conf/defaults.yaml`).
- Budget 2.56 M images seen per run (the Mask2Former ADE20K budget), batch 8, poly schedule
  without warm-up, bf16 (`budget:`, `optim:`). Three seeds (1, 2, 3) per backbone on the test set.
- Learning rate per backbone chosen on Video_07 from five values between 1e-5 and 1e-3 (stage
  `suche`); the chosen values are not part of this release.

The sixteen measured backbones and their names in the paper:

| Key in `conf/` | Paper | Method | Size / patch | Registers | Pretraining corpus |
|---|---|---|---|---|---|
| `mae_vitb16` | MAE-B | MAE | B/16 | 0 | ImageNet-1k |
| `endovit` | EndoViT-B | MAE | B/16 | 0 | Endo700k |
| `dinov2_vits14_reg4_generic` | DINOv2-S | DINOv2 | S/14 | 4 | LVD-142M |
| `dinov2_vitb14_reg4_generic` | DINOv2-B | DINOv2 | B/14 | 4 | LVD-142M |
| `dinov2_vitl14_reg4_generic` | DINOv2-L | DINOv2 | L/14 | 4 | LVD-142M |
| `dinov2_vitb14_generic` | DINOv2-B (no registers) | DINOv2 | B/14 | 0 | LVD-142M |
| `dinov2_vits14_surgenetxl` | SurgeNetXL-v2-S | DINOv2 | S/14 | 4 | SurgeNetXL |
| `dinov2_vitb14_surgenetxl` | SurgeNetXL-v2-B | DINOv2 | B/14 | 0 | SurgeNetXL |
| `dinov2_vitl14_surgenetxl` | SurgeNetXL-v2-L | DINOv2 | L/14 | 4 | SurgeNetXL |
| `gastronet5m_dinov2_vitb14` | GastroNet-B | DINOv2 | B/14 | 4 | GastroNet-5M |
| `dinov3_vits16_generic` | DINOv3-S | DINOv3 | S/16 | 4 | LVD-1689M |
| `dinov3_vitb16_generic` | DINOv3-B | DINOv3 | B/16 | 4 | LVD-1689M |
| `dinov3_vitl16_generic` | DINOv3-L | DINOv3 | L/16 | 4 | LVD-1689M |
| `dinov3_vits16_surgenetxl` | SurgeNetXL-v3-S | DINOv3 | S/16 | 0 | SurgeNetXL |
| `dinov3_vitb16_surgenetxl` | SurgeNetXL-v3-B | DINOv3 | B/16 | 0 | SurgeNetXL |
| `dinov3_vitl16_surgenetxl` | SurgeNetXL-v3-L | DINOv3 | L/16 | 0 | SurgeNetXL |

## Training and prediction export

```bash
# launch arguments of one cell of the campaign plan: overlay, role, budget, seed
python -m frozen_backbones.kampagne.plan --zelle messung/dinov2_vitb14_reg4_generic/s1 --launch-args
# train that cell with a learning rate of your choice, then export its predictions in the PhaKIR PNG layout
python -m frozen_backbones.train.train --overlay $(python -m frozen_backbones.kampagne.plan \
    --zelle messung/dinov2_vitb14_reg4_generic/s1 --launch-args) --set optim.lr=1e-4
python -m frozen_backbones.eval.export_predictions --run-dir outputs/<run_id> --out <dir>
```

`conf/kampagne.yaml` defines the stages of the study; `python -m frozen_backbones.kampagne.plan --check`
counts the cells per stage and `--zellen <stage>` lists their ids. The measurement and counter-arm
cells take the learning rate from `--set optim.lr=<value>`; the companion and layer-sweep cells use
the fixed 1e-4 of the paper. `train.py` also accepts `--overlay` and `--set` directly; one overlay
per backbone lives in `conf/overlays/backbone/`. The run directory name is printed at the start of
training and written to `outputs/`.

## What can be reproduced

| Paper item | Stage and cells | Without the organisers |
|---|---|---|
| Test-set contrasts, groups and ranks (Tables A2, A3, A5, A8, A9; Figures 3 and 4) | `messung/<backbone>/s{1,2,3}` | Training and prediction export, yes. Scores, no: the test videos are hidden and the metric layer is not released. |
| Learning-rate search (Section 2.3) | `suche/<backbone>/lr<value>/s1` on the inner validation video | Training, yes. Selecting the value needs the metric layer. |
| Companion validation (Table A6, Kendall's τ) | `begleiter/<backbone>/fold_v{01,02,03,04,05,07}/s1` | Training, yes. Scoring the held-out public video needs the metric layer. |
| Token-grid counter-arm (Section A.6) | `gegenarm/<DINOv2 backbone>/s1` | As for the measurement cells. |
| Layer sweep (Section A.7) | `layer/<backbone>/tap{3,6,9,12}/fold_v*/s1` | As for the companion cells. |
| Noise margin δ, Friedman test, Kendall's W, seed test | `src/frozen_backbones/eval/statistik.py` | The code, yes. It takes per-run scores, which are not released; `results/` holds seed means and ranges only. |

## Tests

```bash
pytest -m "not gpu and not weights and not data and not slow"   # what CI runs
pytest                                                          # everything; needs a GPU, weights and the public videos
```

The markers are defined in `pyproject.toml`. Tests that read data use the public Video_11 and
Video_13 only.

## Results

`results/` holds the four figures and the ten tables of the paper as PDF, two supplementary
figures, and the per-video and companion-fold tables that the paper refers to but does not print. [`results/README.md`](results/README.md) maps every file to
the paper and states where the numbers come from. The reference statistics are in
`src/frozen_backbones/eval/statistik.py`; the table and figure generators are not part of this
repository.

## Use of AI tools

Large language models were used as a coding assistant while writing this software and its
documentation. The authors reviewed every change and take full responsibility for the code and
for what it produces, in line with the MIDL policy on the use of AI tools.

## Third-party software and models

Software, methods and models this work builds on, each with licence and reference, are listed in
[`THIRD_PARTY.md`](THIRD_PARTY.md).

## Citation

See [`CITATION.cff`](CITATION.cff).

## Licence

Apache-2.0 (`LICENSE`). Backbone weights and the PhaKIR data carry their own licences.
