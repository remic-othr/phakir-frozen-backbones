# phakir-frozen-backbones

Code for *Does surgical pretraining help a frozen backbone? Sixteen frozen ViTs under one
Mask2Former head on PhaKIR instrument instance segmentation* (MIDL 2027, under review).

Sixteen frozen self-supervised ViT backbones (MAE, DINOv2, DINOv3; generic and surgical
pretraining) are compared under one Mask2Former-style head, one training budget and one
evaluation setup on the PhaKIR hidden test set. The paper explains the design and the
results; this repository holds what produced them.

![DSC against HD95 for the sixteen frozen backbones and the challenge teams on the PhaKIR test set](results/figures/fig3_trails.png)

## What is here

| Path | Content |
|---|---|
| `src/frozen_backbones/` | training, prediction export and reference statistics (package `frozen_backbones`) |
| `conf/` | default config, schema, one overlay per backbone, per-backbone input normalisation |
| `splits/` | split manifests with checksums (hidden-set frame lists withheld, see `splits/PROVENANCE.md`) |
| `results/` | figures and tables of the paper as PDF, plus two additional figures (`results/README.md`) |
| `scripts/` | weight download |
| `docker/` | container definition with pinned framework versions |
| `tests/` | unit and integration tests (`pytest`) |

Not released: the PhaKIR test videos and masks, our test-set predictions, the backbone weights,
and the metric layer that mirrors the organisers' evaluation pipeline; scoring was done with
that pipeline (Rückert et al., [doi:10.1016/j.media.2026.103945](https://doi.org/10.1016/j.media.2026.103945)).
Code that needs the metric layer raises `MissingScorerError` with a message saying what is
missing. Trained heads are not released either; they are reproducible
from the public videos with the configurations here.

## Installation

```bash
pip install -e .[dev]            # Python >= 3.12, CPU-only development and tests
docker build -t phakir-frozen-backbones -f docker/Dockerfile .   # GPU runs
```

Commands run from the repository root. Defaults expect the public PhaKIR videos at
`/workspace/data/organized/PhaKIR/public` and backbone weights at `/workspace/foundation_models`
(EndoViT at `/workspace/fm_weights`); runs are written to `outputs/`. All of these are keys under
`paths:` in `conf/defaults.yaml` and can be overridden with `--set paths.<key>=<value>`.

## Data

PhaKIR is available from the challenge organisers (Zenodo DOI
[10.5281/zenodo.15740620](https://doi.org/10.5281/zenodo.15740620), CC BY-NC-SA 4.0). Expected
layout: `<root>/<video>/<frame>.png` and `<root>/<video>/masks/<frame>.png`. Training uses
Video_01 to Video_05, Video_07 and Video_13. Video_11 (public) and Video_12 (hidden) are HeiChole
recordings and are excluded from every role (`splits/PROVENANCE.md`); the test set of this study is
therefore the hidden Video_06, 08, 09 and 14, which are not public.

## Weights

```bash
python scripts/download_weights.py --dest /workspace/foundation_models --verify
```

Sources, licences and checksums are listed in `weights/README.md` and `weights/SHA256SUMS`.
DINOv3 weights are gated on Hugging Face (`HF_TOKEN`); GastroNet-B has to be obtained
manually.

## Training and prediction export

```bash
# launch arguments of one cell of the campaign plan: overlay, role, learning rate, budget, seed
python -m frozen_backbones.kampagne.plan --zelle messung/dinov2_vitb14_reg4_generic/s1 --launch-args
# train that cell, then export the predictions of the run
python -m frozen_backbones.train.train --overlay $(python -m frozen_backbones.kampagne.plan \
    --zelle messung/dinov2_vitb14_reg4_generic/s1 --launch-args)
python -m frozen_backbones.eval.export_predictions --run-dir outputs/<run_id> --out <dir>
```

The measurement cells are `messung/<backbone>/s{1,2,3}` (seeds 1, 2 and 3). Their learning rate is the
per-backbone value in `conf/kampagne.yaml` (`ergebnisse.beste_lernrate`, chosen in the search stage on
the tuning video); `train.py` also accepts `--overlay` and `--set` directly. One overlay per backbone
lives in `conf/overlays/backbone/`. `export_predictions` writes the
predictions in the PhaKIR PNG layout, ready for the organisers' scorer. Roles with an
observation video (`vorlauf`, `suche`) need the metric layer and abort with
`MissingScorerError`; `final_hidden` and `companion` train without evaluation.

## Results

`results/figures` and `results/tables` hold the figures and tables of the paper as PDF, without
captions until the paper is published, plus two additional figures; `results/README.md` lists them. The hidden-set numbers come from the
organisers' evaluation pipeline, the companion numbers from leave-one-video-out runs on the
public videos. The statistics of the paper (noise margin from seed replicates, exact
video bootstrap, Friedman test with Holm correction, Kendall's W) are implemented as a reference in
`src/frozen_backbones/eval/statistik.py`, together with two the paper does not report (TOST, Nemenyi critical
difference); the repository contains no table or figure generators.

`conf/kampagne.yaml` together with `python -m frozen_backbones.kampagne.plan --check` expands the
experimental design (pilot, learning-rate search, measurement with seeds 1, 2 and 3, companion
folds, token-grid counter-arm, layer sweep) into 372 run cells.

## Use of AI tools

AI coding assistants were used while writing this software. The authors reviewed the code and
are responsible for it and for what it produces, in line with the MIDL policy on AI tools.

## Third-party software and models

Software, methods and models used here, each with licence and reference, are listed in
[`THIRD_PARTY.md`](THIRD_PARTY.md). Checksums of the exact weight files are in `weights/SHA256SUMS`.

## Citation

See `CITATION.cff`.

## License

Apache-2.0 (see `LICENSE`). Backbone weights and the PhaKIR data carry their own licences.
