# Results

The figures and tables of the paper as PDF, plus two supplementary figures and two tables the paper
refers to but does not print. Tables are typeset without captions; the captions are in the paper.
Nothing here can be regenerated from this repository: the scores come from the organisers'
evaluation pipeline, and the table and figure generators are not part of the release.

## Where the numbers come from

- Test-set numbers (Video_06, 08, 09, 14) were scored by the organisers' evaluation pipeline
  (Rückert et al., [doi:10.1016/j.media.2026.103945](https://doi.org/10.1016/j.media.2026.103945)).
- Companion numbers come from leave-one-video-out runs on the public videos (stage `begleiter`).
- Every backbone was trained with seeds 1, 2 and 3; a seed mean is the mean over the three seeds.
  The noise margin δ is the 95th percentile of the absolute difference between two seeds of the
  same backbone, pooled over all backbones (`docs/study_design.md`).
- Only per-backbone and per-video aggregates are included: no per-frame values and no test-set
  predictions.

## `figures/`

| File | Paper | Content |
|---|---|---|
| `fig1_overview.pdf` | Figure 1 | pipeline: frozen backbone, four-block read-out, Mask2Former head, organisers' scoring |
| `fig2_design.pdf` | Figure 2 | the grid and the contrasts |
| `fig3_forest.pdf` | Figure 3 | the 21 contrasts in DSC with δ band and video-bootstrap intervals |
| `fig4_groups.pdf` | Figure 4 | seed means of the sixteen backbones and their equivalence groups |
| `figS1_trails.pdf`, `.png` | supplementary | DSC against HD95 for the sixteen backbones and the nine PhaKIR 2024 teams; the PNG is the image in the top-level README |
| `figS2_rank_stability.pdf` | supplementary | rank stability under the frame bootstrap (challengeR) |

## `tables/`

| File | Paper | Content |
|---|---|---|
| `contrast_defs.pdf` | Table 1 | the seven contrasts with arms and declared confounds |
| `symbols.pdf` | Table A1 | notation |
| `groups.pdf` | Table A2 | equivalence groups of the sixteen backbones in DSC |
| `tests.pdf` | Table A3 | Friedman test and seed test per metric |
| `contamination.pdf` | Table A4 | pretraining data audit |
| `rank_stability.pdf` | Table A5 | consensus and bootstrap ranks (challengeR 1.0.5, R 4.4.1, jointly over the sixteen backbones and the nine challenge teams) |
| `companion_contrasts.pdf` | Table A6 | the contrasts on the six companion folds beside their test-set value |
| `backbones.pdf` | Table A7 | the sixteen backbones: size, patch, registers, corpus, method, licence, contrasts |
| `contrasts_results.pdf` | Table A8 | all 21 contrasts in DSC, mAP and HD95 with intervals and confounds |
| `classes.pdf` | Table A9 | domain contrasts per instrument class |
| `per_video.pdf` | not printed | per-video seed means and seed range of every backbone (referred to in Sections 2.4 and 3.3) |
| `companion.pdf` | not printed | companion-fold means of every backbone in DSC, mAP and HD95 (referred to in Section 3.4) |
