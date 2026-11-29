# Results

Figures and tables of the paper as PDF, without captions until the paper is published, plus two additional figures. Nothing here can be
regenerated from this repository; the generators are not part of it.

## Where the numbers come from

- Hidden-set numbers (Video_06, 08, 09, 14) were scored by the organisers' evaluation pipeline
  (DOI 10.1016/j.media.2026.103945).
- Companion numbers come from leave-one-video-out runs on the public videos.
- The statistics are implemented in `src/frozen_backbones/eval/statistik.py` as a reference.
- Only per-model and per-video aggregates are included: no per-frame values and no test-set
  predictions.

## `figures/` (PDF)

| File | Paper |
|---|---|
| `fig0_uebersicht.pdf` | Fig. 1 |
| `fig1_versuchsplan.pdf` | Fig. 2 |
| `fig6_forest.pdf` | Fig. 3 |
| `fig2_ligen.pdf` | Fig. 4 |
| `fig3_trails.pdf` | additional: DSC against HD95, all backbones and teams (`fig3_trails.png` is the copy in the top-level README) |
| `fig4_rangstabilitaet.pdf` | additional: rank stability under frame bootstrap (challengeR) |

## `tables/` (PDF)

Ten tables without captions: `contrast_defs` (main text) and the appendix tables `backbones`,
`contamination`, `contrasts_results`, `groups`, `tests`, `rank_stability`, `classes`, `per_video`,
`companion`. The consensus and bootstrap ranks in `rank_stability` were computed with challengeR
1.0.5 (R 4.4.1) jointly over the 16 backbones and the 9 challenge teams.
