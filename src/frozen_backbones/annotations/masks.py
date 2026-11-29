"""PhaKIR instance mask decoder.

GT encoding: (R, G) selects the class via `PHAKIR_COLOR_TO_CLASS` (arbitrary palette colors, not class ids), B is the
1-based instance id within the class, background is R=G=B=0.
"""

from dataclasses import dataclass

import numpy as np
import torch


# PhaKIR color palette: (R, G) → class_id (1–19)
# Source: PhaKIR Data Description and Labeling Instructions, Table 1
# The B channel encodes the instance ID within a class and is NOT part of the class key.
# Special case: Clip-Applicator has (R=0, G=0) — identical to background's R and G.
# Background pixels are always (0, 0, 0); Clip-Applicator pixels have B > 0.
PHAKIR_COLOR_TO_CLASS: dict[tuple[int, int], int] = {
    ( 60,  50):  1,  # Argonbeamer
    ( 89, 134):  2,  # Bipolar-Clamp
    (128, 128):  3,  # Blunt-Grasper
    (200, 102):  4,  # Blunt-Grasper-Curved
    (179, 102):  5,  # Blunt-Grasper-Spec.
    (  0,   0):  6,  # Clip-Applicator  (disambiguated from background via B > 0)
    ( 80, 140):  7,  # Dissection-Hook
    (255, 100):  8,  # Drainage
    (255, 130):  9,  # Grasper
    (255,   0): 10,  # HF-Coagulation-Probe
    (  0,  80): 11,  # Hook-Clamp
    (204, 153): 12,  # Needle-Probe
    (255, 200): 13,  # Overholt
    (255, 102): 14,  # Palpation-Probe
    ( 30, 144): 15,  # PE-Forceps
    (255, 255): 16,  # Scissor
    ( 40, 120): 17,  # Sponge-Clamp
    (153,   0): 18,  # Suction-Rod
    (153, 102): 19,  # Trocar-Tip
}


@dataclass
class InstanceMask:
    """Single instrument instance."""

    class_id: int  # 1-19 (instrument class)
    instance_id: int  # Instance ID within class
    mask: np.ndarray  # Binary mask [H, W]
    bbox: tuple  # (x_min, y_min, x_max, y_max)
    area: int  # Number of pixels


def decode_instance_masks(rgb_mask: np.ndarray) -> list[InstanceMask]:
    """Decode an RGB-encoded mask [H, W, 3] into InstanceMask objects; raises ValueError on invalid input."""
    if rgb_mask.ndim != 3 or rgb_mask.shape[2] != 3:
        raise ValueError(f"Expected RGB image [H, W, 3], got {rgb_mask.shape}")

    # Extract channels
    r_channel = rgb_mask[:, :, 0].astype(np.int32)
    g_channel = rgb_mask[:, :, 1].astype(np.int32)
    b_channel = rgb_mask[:, :, 2].astype(np.int32)

    # Decode class ID from (R, G) color key using the official PhaKIR palette.
    # A simple R-channel read is WRONG (e.g. Needle-Probe has R=204 but class_id=12).
    class_id_map = np.zeros(rgb_mask.shape[:2], dtype=np.int32)
    for (cr, cg), cid in PHAKIR_COLOR_TO_CLASS.items():
        class_id_map[(r_channel == cr) & (g_channel == cg)] = cid

    # Clip-Applicator edge-case: (R=0, G=0) overlaps with background (0,0,0).
    # Background pixels have B=0 as well; reset them explicitly.
    class_id_map[(r_channel == 0) & (g_channel == 0) & (b_channel == 0)] = 0

    # Decode instance ID from B channel
    instance_id_map = b_channel

    # Find unique (class_id, instance_id) pairs — all pixels with class_id > 0 are foreground.
    foreground_mask = class_id_map > 0

    # Get unique instances
    class_ids = class_id_map[foreground_mask]
    instance_ids = instance_id_map[foreground_mask]

    # Create unique pairs
    unique_pairs = np.unique(np.stack([class_ids, instance_ids], axis=1), axis=0)

    instances = []

    for class_id, instance_id in unique_pairs:
        if class_id == 0:  # Skip background
            continue

        # Create binary mask for this instance
        instance_mask = (class_id_map == class_id) & (instance_id_map == instance_id)

        # Skip if empty
        if not instance_mask.any():
            continue

        # Compute bounding box
        rows, cols = np.where(instance_mask)
        x_min, x_max = cols.min(), cols.max()
        y_min, y_max = rows.min(), rows.max()

        # Compute area
        area = instance_mask.sum()

        instances.append(
            InstanceMask(
                class_id=int(class_id),
                instance_id=int(instance_id),
                mask=instance_mask,
                bbox=(int(x_min), int(y_min), int(x_max), int(y_max)),
                area=int(area),
            )
        )

    # Post-condition: every instance produced by this function must have a valid
    # class_id (1..19) and a non-negative integer instance_id.
    # class_id comes from the palette dict whose values are exactly 1..19, so a
    # violation here would indicate a bug in the palette lookup above.
    for inst in instances:
        assert 1 <= inst.class_id <= 19, (
            f"[decode_instance_masks] internal error: class_id={inst.class_id} not in [1..19]. "
            f"Check PHAKIR_COLOR_TO_CLASS palette."
        )
        assert isinstance(inst.instance_id, int) and inst.instance_id >= 0, (
            f"[decode_instance_masks] internal error: instance_id={inst.instance_id} "
            f"must be a non-negative int (B-channel value)."
        )

    return instances


def validate_instance_masks(instances: list[InstanceMask], image_shape: tuple) -> None:
    """Check that instances do not overlap, fit the image and carry class ids in [1, 19]; raises ValueError."""
    height, width = image_shape
    overlap_map = np.zeros((height, width), dtype=np.int32)

    for inst in instances:
        # Check class ID
        if not (1 <= inst.class_id <= 19):
            raise ValueError(f"Invalid class_id: {inst.class_id}, must be in [1, 19]")

        # Check mask shape
        if inst.mask.shape != (height, width):
            raise ValueError(
                f"Mask shape {inst.mask.shape} doesn't match image {(height, width)}"
            )

        # Check for overlaps
        overlap_mask = overlap_map & inst.mask
        if overlap_mask.any():
            raise ValueError(
                f"Instance (class={inst.class_id}, id={inst.instance_id}) "
                f"overlaps with another instance"
            )

        overlap_map |= inst.mask


def instances_to_tensor(instances: list[InstanceMask], image_shape: tuple) -> dict:
    """Stack instances into tensors: masks [N,H,W] bool, class_ids/instance_ids/areas [N] long, bboxes [N,4] float."""
    if not instances:
        height, width = image_shape
        return {
            "masks": torch.zeros((0, height, width), dtype=torch.bool),
            "class_ids": torch.zeros((0,), dtype=torch.long),
            "instance_ids": torch.zeros((0,), dtype=torch.long),
            "bboxes": torch.zeros((0, 4), dtype=torch.float32),
            "areas": torch.zeros((0,), dtype=torch.long),
        }

    return {
        "masks": torch.tensor(
            np.stack([inst.mask for inst in instances]), dtype=torch.bool
        ),
        "class_ids": torch.tensor(
            [inst.class_id for inst in instances], dtype=torch.long
        ),
        "instance_ids": torch.tensor(
            [inst.instance_id for inst in instances], dtype=torch.long
        ),
        "bboxes": torch.tensor(
            [inst.bbox for inst in instances], dtype=torch.float32
        ),
        "areas": torch.tensor(
            [inst.area for inst in instances], dtype=torch.long
        ),
    }
