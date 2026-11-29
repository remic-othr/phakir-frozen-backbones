"""Class-ID mappings for PhaKIR.

External annotation space:
    Palette / JSON class ids in [1, 19]

Internal model space:
    Contiguous foreground ids in [0, 18]
    Background / no-object is handled separately at index `num_classes == 19`
"""

from __future__ import annotations

import torch


NUM_PHAKIR_CLASSES: int = 19
PALETTE_CLASS_ID_MIN: int = 1
PALETTE_CLASS_ID_MAX: int = 19

# PhaKIR label table: background, 19 instruments, Claw-Forceps appended as ID 20.
PHAKIR_LABELS: dict[int, dict] = {
    0: {"name": "Background", "color": (0, 0, 0)},
    1: {"name": "Argonbeamer", "color": (60, 50, 50)},
    2: {"name": "Bipolar-Clamp", "color": (89, 134, 179)},
    3: {"name": "Blunt-Grasper", "color": (128, 128, 128)},
    4: {"name": "Blunt-Grasper-Curved", "color": (200, 102, 235)},
    5: {"name": "BLunt-Grasper-Spec", "color": (179, 102, 235)},
    6: {"name": "Clip-Applicator", "color": (0, 0, 255)},
    7: {"name": "Dissection-Hook", "color": (80, 140, 0)},
    8: {"name": "Drainage", "color": (255, 100, 0)},
    9: {"name": "Grasper", "color": (255, 130, 0)},
    10: {"name": "HF-Coagulation-Probe", "color": (255, 0, 153)},
    11: {"name": "Hook-Clamp", "color": (0, 80, 80)},
    12: {"name": "Needle-Probe", "color": (204, 153, 153)},
    13: {"name": "Overholt", "color": (255, 200, 170)},
    14: {"name": "Palpation-Probe", "color": (255, 102, 255)},
    15: {"name": "PE-Forceps", "color": (30, 144, 1)},
    16: {"name": "Scissor", "color": (255, 255, 0)},
    17: {"name": "Sponge-Clamp", "color": (40, 120, 80)},
    18: {"name": "Suction-Rod", "color": (153, 0, 204)},
    19: {"name": "Trocar-Tip", "color": (153, 102, 0)},
    20: {"name": "Claw-Forceps", "color": (240, 80, 5)},
}


def palette_to_model_class_id(class_id: int) -> int:
    """Map external PhaKIR palette id [1,19] -> internal model id [0,18]."""
    if not (PALETTE_CLASS_ID_MIN <= int(class_id) <= PALETTE_CLASS_ID_MAX):
        raise ValueError(
            f"Invalid PhaKIR palette class_id {class_id}, expected [{PALETTE_CLASS_ID_MIN}, {PALETTE_CLASS_ID_MAX}]"
        )
    return int(class_id) - 1


def model_to_palette_class_id(class_id: int) -> int:
    """Map internal model id [0,18] -> external PhaKIR palette id [1,19]."""
    if not (0 <= int(class_id) < NUM_PHAKIR_CLASSES):
        raise ValueError(
            f"Invalid internal model class_id {class_id}, expected [0, {NUM_PHAKIR_CLASSES - 1}]"
        )
    return int(class_id) + 1


def remap_palette_tensor_to_model(class_ids: torch.Tensor) -> torch.Tensor:
    """Vectorized palette->model remap for tensors with external class ids [1,19]."""
    if class_ids.numel() == 0:
        return class_ids
    if int(class_ids.min().item()) < PALETTE_CLASS_ID_MIN or int(class_ids.max().item()) > PALETTE_CLASS_ID_MAX:
        raise ValueError(
            f"Invalid palette class_ids range [{int(class_ids.min().item())}, {int(class_ids.max().item())}], "
            f"expected [{PALETTE_CLASS_ID_MIN}, {PALETTE_CLASS_ID_MAX}]"
        )
    return class_ids - 1
