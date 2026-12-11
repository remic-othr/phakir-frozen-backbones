"""Split files published in the repository contain no confidential or internal fields."""
from __future__ import annotations

import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
HIDDEN_VIDEOS = ("video_06", "video_08", "video_09", "video_12", "video_14")


@pytest.mark.parametrize("datei", sorted((ROOT / "splits").glob("*.sha256")), ids=lambda p: p.name)
def test_sha256_ohne_private_zeilen(datei):
    private = [z for z in datei.read_text(encoding="utf-8").splitlines() if "private/" in z]
    assert not private, f"{len(private)} private/ lines in {datei.name}"


def test_hidden_split_ohne_framelisten_fuer_private_videos():
    d = json.loads((ROOT / "splits" / "phakir_hidden_v2.json").read_text(encoding="utf-8"))
    videos = d["videos"]
    for v in HIDDEN_VIDEOS:
        assert v in videos, v
        assert "frames" not in videos[v], f"{v} carries a frame list"
        for feld in d["redaction"]["removed_video_fields"]:
            assert feld not in videos[v], f"{v} carries withheld field {feld}"
    oeffentlich = [v for v in videos if v not in HIDDEN_VIDEOS]
    assert oeffentlich and all("frames" in videos[v] for v in oeffentlich)


def _schluessel_je_ebene(d: dict) -> dict:
    return {
        "top": set(d),
        "inhaltspruefsummen": set(d["inhaltspruefsummen"]),
        "population": set(d["population"]),
        "redaction": set(d["redaction"]),
        "rollen": set(d["rollen"]),
        "ausgeschlossen": set(d["rollen"]["ausgeschlossen"]),
        "fold": {k for fold in d["rollen"]["companion_folds"] for k in fold},
    }


def test_hidden_split_schluessel_sind_feste_whitelist():
    """The manifest carries exactly these keys; a new key must be added here deliberately."""
    d = json.loads((ROOT / "splits" / "phakir_hidden_v2.json").read_text(encoding="utf-8"))
    erwartet = {
        "top": {"entscheidung", "inhaltspruefsummen", "population", "redaction", "rollen", "schema", "videos", "zuschnitt"},
        "inhaltspruefsummen": {"datei", "n_dateien", "sha256", "umfang"},
        "population": {"bild", "leere_frames", "maske", "regel"},
        "redaction": {"note", "removed_population_fields", "removed_video_fields"},
        "rollen": {
            "ausgeschlossen", "companion_folds", "inner_val", "inner_val_regel", "test_hidden", "train_hidden",
        },
        "ausgeschlossen": {"beleg", "grund", "videos"},
        "fold": {"id", "test", "train_final"},
    }
    assert _schluessel_je_ebene(d) == erwartet
