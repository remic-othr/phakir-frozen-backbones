"""Split files published in the repository contain no confidential or internal fields."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parent.parent
HIDDEN_VIDEOS = ("video_06", "video_08", "video_09", "video_12", "video_14")


def _walk(obj, pfad=""):
    """Yield (path, key, value) for every dict entry and (path, None, value) for list items."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{pfad}/{k}", k, v
            yield from _walk(v, f"{pfad}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield f"{pfad}[{i}]", None, v
            yield from _walk(v, f"{pfad}[{i}]")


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


def test_hidden_split_textfelder_ohne_interne_verweise():
    d = json.loads((ROOT / "splits" / "phakir_hidden_v2.json").read_text(encoding="utf-8"))
    texte = [(p, v) for p, _, v in _walk(d) if isinstance(v, str)]
    muster = re.compile(r"\.md\b|ADR-|\bPL\b|Stufe")
    treffer = [(p, v[:60]) for p, v in texte if muster.search(v)]
    assert not treffer, f"internal references in manifest text: {treffer[:5]}"
