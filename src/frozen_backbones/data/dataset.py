"""PhaKIR instance segmentation dataset (frame level).

Decoding is "corrected" only (clip applicator separated from the background via B>0) and mirrors
`annotations.masks.decode_instance_masks`; `_decode_instances_fast` is a byte-identical, much faster copy for the
training path. `evaluated_classes` is validated but does not filter training instances (all 19 classes train).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch

from frozen_backbones.annotations.class_mapping import palette_to_model_class_id
from frozen_backbones.annotations.masks import PHAKIR_COLOR_TO_CLASS
from frozen_backbones.data.augment import ScaleJitterCrop
from frozen_backbones.data.index import FrameRecord


_SUPPORTED_DECODINGS = ("corrected",)

# Packed (R,G) key (r<<8 | g) -> palette class, compared sequentially. A gather LUT was slower: the large
# `.astype()` allocations dominate, so only one is used (R -> uint16).
_PACKED_RG_TO_CLASS = {(_cr << 8) | _cg: _cid for (_cr, _cg), _cid in PHAKIR_COLOR_TO_CLASS.items()}


def _decode_instances_fast(mask_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Byte-identical faster replacement for `decode_instance_masks` plus the label mapping (training path only).

    Instance order matches the original: ascending (class_id, instance_id), via the packed key
    `class_id*256+instance_id`. Decoding is 'corrected': (R=0,G=0) is background only where B=0, clip
    applicators (palette class 6) share that (R,G) key.
    """
    r = mask_rgb[:, :, 0]  # uint8 view, no copy
    g = mask_rgb[:, :, 1]  # uint8 view, no copy
    b = mask_rgb[:, :, 2]  # uint8 view, no copy

    rg_packed = r.astype(np.uint16)  # the only `.astype()` of this function
    rg_packed <<= 8
    rg_packed |= g

    class_id_map = np.zeros(rg_packed.shape, dtype=np.uint8)
    for packed_key, cid in _PACKED_RG_TO_CLASS.items():
        class_id_map[rg_packed == packed_key] = cid

    # rg_packed==0 is background or clip applicator; only B=0 is true background.
    class_id_map[(rg_packed == 0) & (b == 0)] = 0

    foreground_mask = class_id_map > 0
    if not foreground_mask.any():
        return np.zeros((0, *mask_rgb.shape[:2]), dtype=bool), np.zeros((0,), dtype=np.int64)

    combined = class_id_map.astype(np.uint16) * 256
    combined += b
    unique_vals = np.unique(combined[foreground_mask])

    masks: list[np.ndarray] = []
    labels: list[int] = []
    for val in unique_vals:
        class_id = int(val // 256)
        instance_mask = combined == val
        masks.append(instance_mask)
        labels.append(palette_to_model_class_id(class_id))

    return np.stack(masks, axis=0), np.array(labels, dtype=np.int64)


class PhaKIRInstanceDataset:
    """Frame-level training/observation dataset.

    `__getitem__` returns image and instance masks at `train_res` (augmentation, or plain resize if `augment=None`).
    `get_native()` returns the image and the raw RGB-coded mask PNG at native resolution (1080x1920).
    """

    def __init__(
        self,
        records: list[FrameRecord],
        train_res: tuple[int, int],
        augment: ScaleJitterCrop | None,
        decoding: str,
        evaluated_classes: list[int] | None = None,
    ):
        if decoding not in _SUPPORTED_DECODINGS:
            raise ValueError(
                f"PhaKIRInstanceDataset supports only decoding={_SUPPORTED_DECODINGS}, got: {decoding!r}"
            )
        if evaluated_classes is not None:
            for c in evaluated_classes:
                if not (1 <= int(c) <= 19):
                    raise ValueError(f"evaluated_classes: palette id {c!r} outside [1, 19]")

        self.records = records
        self.train_res = (int(train_res[0]), int(train_res[1]))
        self.augment = augment
        self.decoding = decoding
        self.evaluated_classes = list(evaluated_classes) if evaluated_classes is not None else None

    def __len__(self) -> int:
        return len(self.records)

    def _read_image_and_mask(self, record: FrameRecord) -> tuple[np.ndarray, np.ndarray]:
        return _read_rgb(record.image_path), _read_rgb(record.mask_path)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        image, mask_rgb = self._read_image_and_mask(record)
        orig_hw = (image.shape[0], image.shape[1])

        masks, labels = _decode_instances_fast(mask_rgb)

        if self.augment is not None:
            image, masks, labels = self.augment(image, masks, labels)
        else:
            image, masks = _resize_to_train_res(image, masks, self.train_res)
            if masks.shape[0]:
                keep = masks.reshape(masks.shape[0], -1).any(axis=1)
                masks, labels = masks[keep], labels[keep]

        return {
            "image": image,  # uint8 HWC RGB at train_res
            "masks": torch.from_numpy(np.ascontiguousarray(masks)).bool(),
            "labels": torch.from_numpy(np.ascontiguousarray(labels)).long(),
            "video": record.video,
            "frame_id": record.frame_id,
            "orig_hw": orig_hw,
        }

    def get_native(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Image and raw RGB mask PNG at native resolution (1080x1920), unscaled; `gt_rgb` is not decoded."""
        record = self.records[idx]
        return self._read_image_and_mask(record)


def _read_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read file (cv2.imread returned None): {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _resize_to_train_res(
    image: np.ndarray, masks: np.ndarray, train_res: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    h, w = train_res
    image_resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    if masks.shape[0] == 0:
        masks_resized = np.zeros((0, h, w), dtype=bool)
    else:
        masks_resized = np.stack(
            [
                cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                for m in masks
            ],
            axis=0,
        )
    return image_resized, masks_resized


def collate(batch: list[dict]) -> dict:
    """Collate to a uint8 image tensor [B,3,H,W] (the backbone normalizes) and lists for masks/labels/meta."""
    images = np.stack([b["image"] for b in batch], axis=0)  # [B,H,W,3] uint8
    image_tensor = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).contiguous()

    return {
        "image": image_tensor,
        "masks": [b["masks"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "video": [b["video"] for b in batch],
        "frame_id": [b["frame_id"] for b in batch],
        "orig_hw": [b["orig_hw"] for b in batch],
    }
