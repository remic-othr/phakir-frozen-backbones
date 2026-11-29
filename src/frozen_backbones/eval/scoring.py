"""Scoring entry point of the PhaKIR evaluation.

The reported scores come from the evaluation pipeline of the PhaKIR organisers (Rueckert et al.,
doi:10.1016/j.media.2026.103945), which is not distributed. `score_predictions` documents the expected
input and always raises `MissingScorerError`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import NoReturn

from frozen_backbones.errors import SCORER_MISSING_MESSAGE, MissingScorerError


def score_predictions(pred_root: Path, videos: Sequence[str]) -> NoReturn:
    """Score predictions written by `frozen_backbones.eval.export_predictions`.

    `pred_root` holds `instrument_segmentation/<team>/<Video_XX>/<Video_XX>_Masks/<subdir>/frame_<id>.png`
    (RGB-coded single-label PNGs); `videos` lists display names such as `Video_13`.
    Not available without the organisers' pipeline.
    """
    raise MissingScorerError(SCORER_MISSING_MESSAGE)
