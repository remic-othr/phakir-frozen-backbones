"""Frame index with existence check: a frame belongs to the population iff `<video>/masks/<frame_id>.png` exists.

`build_index` takes one data root or a `{video: root}` mapping (public and private videos sit on different roots).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrameRecord:
    video: str
    frame_id: str
    image_path: str
    mask_path: str


def _root_for(data_root: str | Path | Mapping[str, str | Path], video: str) -> Path:
    if isinstance(data_root, Mapping):
        try:
            return Path(data_root[video])
        except KeyError:
            raise KeyError(
                f"build_index: no root for video {video!r} in the mapping (known: {sorted(data_root)})"
            ) from None
    return Path(data_root)


def build_index(
    data_root: str | Path | Mapping[str, str | Path],
    frames: list[tuple[str, str]],
) -> list[FrameRecord]:
    """Build FrameRecords from (video, frame_id) pairs, checking that the files exist.

    `data_root` is one root or a `{video: root}` mapping. Paths are `<root>/<video>/<frame_id>.png` (image) and
    `<root>/<video>/masks/<frame_id>.png` (mask).

    Raises:
        FileNotFoundError: lists all missing paths at once rather than stopping at the first.
    """
    records: list[FrameRecord] = []
    missing: list[str] = []

    for video, frame_id in frames:
        root = _root_for(data_root, video)
        image_path = root / video / f"{frame_id}.png"
        mask_path = root / video / "masks" / f"{frame_id}.png"

        image_ok = image_path.is_file()
        mask_ok = mask_path.is_file()
        if not image_ok:
            missing.append(str(image_path))
        if not mask_ok:
            missing.append(str(mask_path))
        if image_ok and mask_ok:
            records.append(
                FrameRecord(
                    video=video,
                    frame_id=frame_id,
                    image_path=str(image_path),
                    mask_path=str(mask_path),
                )
            )

    if missing:
        raise FileNotFoundError(
            f"build_index: {len(missing)} missing file(s), e.g. {missing[:5]}"
        )

    return records
