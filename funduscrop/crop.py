"""Square crop around one fundus field, black outside the circle (removes printed text and paper)."""
from __future__ import annotations

import cv2
import numpy as np


def crop_field(image: np.ndarray, cx: float, cy: float, r: float, *, margin: float = 0.02,
               size: int | None = None, mask_outside: bool = True) -> np.ndarray:
    """Return a square crop (same channel order as ``image``) centred on the circle.

    Parts of the square outside the photo are padded black, so a field clipped by the camera mask
    stays centred. With ``mask_outside`` every pixel outside the circle becomes black.
    """
    if r <= 0:
        raise ValueError("Radius must be positive.")
    height, width = image.shape[:2]
    half = r * (1 + margin)
    side = max(2, int(round(2 * half)))
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    out = np.zeros((side, side) + image.shape[2:], dtype=image.dtype)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x0 + side, width), min(y0 + side, height)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = image[sy0:sy1, sx0:sx1]
    if mask_outside:
        alpha = np.zeros((side, side), np.uint8)
        # 1.5% inside the fitted edge, so a sliver of white report paper never shows as a bright ring.
        cv2.circle(alpha, (int(round(cx - x0)), int(round(cy - y0))), max(1, int(round(r * 0.985))), 255, thickness=cv2.FILLED, lineType=cv2.LINE_AA)
        weight = (alpha.astype(np.float32) / 255)[..., None] if out.ndim == 3 else alpha.astype(np.float32) / 255
        out = (out.astype(np.float32) * weight).round().astype(image.dtype)
    if size:
        interpolation = cv2.INTER_AREA if size < side else cv2.INTER_LANCZOS4
        out = cv2.resize(out, (size, size), interpolation=interpolation)
    return out
