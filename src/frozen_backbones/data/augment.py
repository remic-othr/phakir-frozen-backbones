"""Scale jitter, random crop/padding and horizontal flip (plus an optional color-jitter hook)."""

from __future__ import annotations

import cv2
import numpy as np


class ScaleJitterCrop:
    """Scale jitter, random crop/padding to the training resolution, horizontal flip.

    The base scale is per axis (train_res axis / native image axis), not one shared 16:9 factor, because the patch14
    train resolution (574x1022) deliberately does not share the native aspect ratio. The factor s ~ U[scale_range]
    zooms both axes equally; then a random crop if the scaled image is at least train_res, otherwise zero padding at
    the bottom/right. Instances that are empty after the crop are removed; the flip has probability p.
    """

    def __init__(
        self,
        train_res: tuple[int, int],
        scale_range: tuple[float, float],
        hflip_p: float,
        rng: np.random.Generator,
        color_jitter: dict | None = None,
    ):
        self.train_res = (int(train_res[0]), int(train_res[1]))
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.hflip_p = float(hflip_p)
        self.rng = rng
        # Color jitter is an interface only (default None = off).
        self.color_jitter = color_jitter

    def __call__(
        self, image: np.ndarray, masks: np.ndarray, labels: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_t, w_t = self.train_res
        h0, w0 = image.shape[:2]

        # Per-axis scales against the actual native size of this frame (not an assumed 16:9 ratio).
        s = float(self.rng.uniform(self.scale_range[0], self.scale_range[1]))
        base_scale_h = h_t / h0
        base_scale_w = w_t / w0

        h1 = max(1, round(h0 * base_scale_h * s))
        w1 = max(1, round(w0 * base_scale_w * s))

        image = cv2.resize(image, (w1, h1), interpolation=cv2.INTER_LINEAR)
        masks = _resize_masks(masks, h1, w1)

        if h1 >= h_t and w1 >= w_t:
            top = int(self.rng.integers(0, h1 - h_t + 1))
            left = int(self.rng.integers(0, w1 - w_t + 1))
            image = image[top : top + h_t, left : left + w_t]
            masks = masks[:, top : top + h_t, left : left + w_t]
        else:
            pad_h = max(0, h_t - h1)
            pad_w = max(0, w_t - w1)
            image = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
            image = image[:h_t, :w_t]
            if masks.shape[0]:
                masks = np.pad(masks, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=False)
            else:
                masks = np.zeros((0, h1 + pad_h, w1 + pad_w), dtype=bool)
            masks = masks[:, :h_t, :w_t]

        if masks.shape[0]:
            keep = masks.reshape(masks.shape[0], -1).any(axis=1)
            masks, labels = masks[keep], labels[keep]

        if self.rng.uniform() < self.hflip_p:
            image = np.ascontiguousarray(image[:, ::-1])
            if masks.shape[0]:
                masks = np.ascontiguousarray(masks[:, :, ::-1])

        if self.color_jitter is not None:
            image = _apply_color_jitter(image, self.color_jitter, self.rng)

        return image, masks, labels


def _resize_masks(masks: np.ndarray, h1: int, w1: int) -> np.ndarray:
    """Nearest-neighbour resize of instance masks via one label map and N cheap comparisons at the target size.

    Equivalent to resizing each mask separately only because the decoded instances partition the foreground pixels
    (pairwise disjoint) and nearest-neighbour picks a fixed source pixel per target position. Invalid if the
    decoding ever allows overlapping instances.
    """
    n = masks.shape[0]
    if n == 0:
        return np.zeros((0, h1, w1), dtype=bool)
    h0, w0 = masks.shape[1], masks.shape[2]
    label_map = np.zeros((h0, w0), dtype=np.int16)
    for i in range(n):
        label_map[masks[i]] = i + 1
    resized_label = cv2.resize(label_map, (w1, h1), interpolation=cv2.INTER_NEAREST)
    return np.stack([resized_label == (i + 1) for i in range(n)], axis=0)


def _apply_color_jitter(image: np.ndarray, color_jitter: dict, rng: np.random.Generator) -> np.ndarray:
    """Photometric jitter hook (default off): brightness, contrast, saturation, hue in that order.

    Brightness/contrast/saturation factors are uniform in [1-x, 1+x]; hue is an additive shift in degrees.
    """
    out = image.astype(np.float32)

    brightness = color_jitter.get("brightness")
    if brightness:
        factor = 1.0 + rng.uniform(-brightness, brightness)
        out = out * factor

    contrast = color_jitter.get("contrast")
    if contrast:
        factor = 1.0 + rng.uniform(-contrast, contrast)
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = (out - mean) * factor + mean

    out = np.clip(out, 0, 255).astype(np.uint8)

    saturation = color_jitter.get("saturation")
    hue = color_jitter.get("hue")
    if saturation or hue:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        if saturation:
            factor = 1.0 + rng.uniform(-saturation, saturation)
            hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
        if hue:
            shift = rng.uniform(-hue, hue) * 180.0
            hsv[..., 0] = (hsv[..., 0] + shift) % 180.0
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return out
