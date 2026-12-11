"""Mask decoding regression: known multi-instance frame counts in video_13 (video_11: 0).

Marked `data`: needs real image and mask files.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import pytest

from frozen_backbones.annotations.masks import decode_instance_masks
from frozen_backbones.data.index import build_index
from frozen_backbones.data.splits import frames_for, load_manifest


_MODULE_DIR = Path(__file__).resolve().parent.parent
_SPLITS_DIR = _MODULE_DIR / "splits"
_MANIFEST_PATH = _SPLITS_DIR / "phakir_hidden_v2.json"
_CHECKSUMS_PATH = _SPLITS_DIR / "phakir_hidden_v2.sha256"
_DATA_ROOT = "/workspace/data/organized/PhaKIR/public"

_EXPECTED_MULTI_INSTANCE_FRAMES = {"video_11": 0, "video_13": 121}


def _count_multi_instance_frames(video: str) -> int:
    manifest = load_manifest(_MANIFEST_PATH, _CHECKSUMS_PATH)
    pairs = frames_for(manifest, [video])
    records = build_index(_DATA_ROOT, pairs)

    n_multi = 0
    for record in records:
        bgr = cv2.imread(record.mask_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(record.mask_path)
        mask_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        instances = decode_instance_masks(mask_rgb)

        per_class_instance_ids: dict = defaultdict(set)
        for inst in instances:
            per_class_instance_ids[inst.class_id].add(inst.instance_id)

        if any(len(ids) >= 2 for ids in per_class_instance_ids.values()):
            n_multi += 1

    return n_multi


@pytest.mark.data
@pytest.mark.parametrize("video,expected", sorted(_EXPECTED_MULTI_INSTANCE_FRAMES.items()))
def test_multi_instance_frame_count_matches_known_verification(video, expected):
    assert _count_multi_instance_frames(video) == expected
