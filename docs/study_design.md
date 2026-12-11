# Study design

This document states the design that the paper tests, in the terms of the configuration in this
repository. It is a summary of Sections 2.2, 2.4 and 2.5 of the paper; the paper is the reference.

## Hypothesis

Under the same trained head, a frozen surgical backbone outperforms its frozen generic
initialisation. "Surgical" means continued pretraining on endoscopic video of surgery or of the
gastrointestinal tract.

## Grid

Sixteen frozen backbones, each a plain Vision Transformer, cross three factors:

- pretraining method: MAE, DINOv2, DINOv3;
- domain: generic or surgical;
- size: S, B, L.

DINOv2 and DINOv3 are fully crossed at S, B and L. MAE exists at size B only, and so does
GastroNet, a DINOv2-B continued on gastrointestinal endoscopy. The backbones of one method and
domain at sizes S, B and L form a series. DINOv2-B without register tokens is the sixteenth
backbone and serves only as a control arm. The keys and names are listed in the README.

Every backbone runs through the same loader and head. The head reads four blocks of the backbone
(`head.taps` in `conf/defaults.yaml`), resamples each to a 36×64 token grid, normalises and
projects it, and feeds a Mask2Former decoder. Only these read-out layers and the head are trained.

## Contrasts

A contrast is a pair of backbones, arm A and arm B, that differ in one factor and agree in the
others as far as the published models allow. Its value is the difference of the seed means,
arm B minus arm A. Positive means arm B is better in DSC and mAP and worse in HD95.

| Contrast | ID | Arm A | Arm B | Declared confound |
|---|---|---|---|---|
| Domain | D1 | MAE-B | EndoViT-B | smaller surgical corpus |
| Domain | D2 | DINOv2-B | SurgeNetXL-v2-B | surgical counterpart drops registers |
| Domain | D3 | DINOv2-B | GastroNet-B | documented from scratch, weights continue from DINOv2-B |
| Domain | D4 | DINOv3-S, -B, -L | SurgeNetXL-v3-S, -B, -L | surgical counterpart drops registers |
| Corpus | C1 | GastroNet-B | SurgeNetXL-v2-B | registers and initialisation |
| Size | R1 | S or B of a series | B or L of the same series | registers, initialisation, distillation |
| Method | R2 | DINOv2 | DINOv3, same size and domain | patch 14 versus 16; corpus, objective; registers and initialisation in the surgical S and L steps |

The six domain contrasts D1 to D4 test the hypothesis: arm B continues the pretraining of arm A.
SurgeNetXL-v2-S and -L share no weights with DINOv2 of their size and enter only the reference
contrasts. C1 changes the corpus, not the domain. R1 and R2 put the domain effect in proportion
to a change of size or of pretraining method. Measured at several sizes and in both domains, the
seven contrasts yield 21 values. No pair differs in exactly one thing; the confounds are declared,
not removed, and two of them are tested (register control, token-grid counter-arm).

## Noise margin and decision rule

Every backbone is trained three times with seeds 1, 2 and 3 under the same configuration. For each
metric, the noise margin δ is the 95th percentile of the absolute difference between two seeds of
the same backbone, pooled over all backbones and seed pairs. Implementation:
`seed_delta` in `src/frozen_backbones/eval/statistik.py`.

A contrast *helps* if arm B is better by more than δ, *hurts* if it is worse by more than δ, and
lies *within* δ otherwise. Its interval comes from the exact video bootstrap over the four test
videos (`src/frozen_backbones/eval/bootstrap.py`). A contrast within δ whose interval extends beyond
±δ is called *undecided*.

The rules of the analysis, including δ as a rule, were fixed before any test video was scored.
Only the value of δ follows from the test scores.

## Scoring

The organisers of the PhaKIR challenge scored every run with the evaluation pipeline of the
challenge on the four hidden test videos (Video_06, 08, 09 and 14). The pipeline matches predicted
to ground-truth instances by IoU and reports DSC, mAP and HD95. Within a video, every metric is
averaged over frames per class and then over classes; the per-video scores are averaged with equal
weight. Each run is scored by bootstrapping the annotated test frames 10,000 times per video, as
in the challenge.

The pipeline and the metric layer are not part of this repository. `eval/scoring.py` raises
`MissingScorerError` where the code would call them.

## Hyperparameters

All hyperparameters were fixed on public videos. The learning rate of each backbone was chosen on
Video_07 from five values between 1e-5 and 1e-3 (stage `suche` in `conf/kampagne.yaml`), by the
best mean rank over DSC, mAP and HD95; the chosen values are not part of this release. The budget
of 2.56 M images seen is the Mask2Former budget for ADE20K. Everything else is shared across
backbones and stated in `conf/defaults.yaml`.

## Companion validation

A second measurement on public videos only: six leave-one-video-out folds, each holding out one
Munich training video, with one seed and a fixed learning rate of 1e-4 (stage `begleiter`).
Video_13, the only Weilheim training video, is never held out. Kendall's τ between the order of the
sixteen backbones on the companion folds and on the test set measures whether the comparison can be
repeated without the test set.

## Checks

- Register control: DINOv2-B without registers, an independent generic run of the same recipe,
  tests whether register tokens explain D2.
- Token-grid counter-arm (stage `gegenarm`): the six DINOv2 arms of R2 rerun at 504×896 pixels,
  which gives the same 36×64 token grid as the patch-16 models, to test the patch-size confound.
- Layer sweep (stage `layer`): one block at a time (blocks 3, 6, 9, 12) for one ViT-B per
  pretraining method on the companion folds, to measure what the fixed four-block read-out costs.
- Pretraining data audit: the documented pretraining corpora were checked for PhaKIR videos; the
  two videos that appear in one corpus through HeiChole are excluded from training and test.
