"""Stubs for components that need material not distributed with this repository (scorer)."""
from __future__ import annotations

import pytest

from frozen_backbones.errors import SCORER_MISSING_MESSAGE, MissingScorerError
from frozen_backbones.eval.scoring import score_predictions


def test_score_predictions_raises_missing_scorer(tmp_path):
    with pytest.raises(MissingScorerError, match="not distributed"):
        score_predictions(tmp_path / "pred", ["Video_13"])


def test_scorer_message_cites_challenge_paper():
    assert "10.1016/j.media.2026.103945" in SCORER_MISSING_MESSAGE
    assert "export_predictions" in SCORER_MISSING_MESSAGE
