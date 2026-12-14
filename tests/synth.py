"""Synthetic test images that mimic the layouts seen in the real export (no patient data is used).

* square photo, black camera background, one eye                 (e.g. 3608x3608, series OD/OS)
* white report page with two printed photos                       (A4 landscape ~1.41, series ODS)
* wide 1936x1048 frame, two touching fields clipped top/bottom    (series ODS)
* external eye photo filling the frame                            (not a CFP)
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def draw_fundus(img: np.ndarray, cx: float, cy: float, r: float, *, disc: str = "right", clip: float | None = None, dim: float = 1.0) -> None:
    """Paint a fundus-like field (BGR) in place. ``disc`` = side of the optic disc; ``clip`` = keep |y-cy| <= clip*r."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.hypot(xx - cx, yy - cy) / r
    inside = d <= 1
    if clip:
        inside &= np.abs(yy - cy) <= clip * r
    shade = (1 - 0.45 * d ** 2).clip(0.3, 1) * dim
    rng = np.random.default_rng(int(cx * 7 + cy))
    for channel, base in enumerate((40, 85, 205)):
        layer = (base * shade + rng.normal(0, 4, (h, w))).clip(0, 255)
        img[..., channel] = np.where(inside, layer, img[..., channel])
    sign = 1 if disc == "right" else -1
    dx, dy = cx + sign * 0.32 * r, cy - 0.03 * r
    field = np.zeros((h, w), np.uint8)
    cv2.circle(field, (int(cx), int(cy)), int(r), 255, -1)
    if clip:
        field[: max(0, int(cy - clip * r))] = 0
        field[int(cy + clip * r) + 1:] = 0
    vessels = np.zeros_like(img)
    for angle in np.linspace(-2.4, 2.4, 7):
        end = (int(dx - sign * np.cos(angle) * r * 0.9), int(dy + np.sin(angle) * r * 0.6))
        cv2.line(vessels, (int(dx), int(dy)), end, (25, 35, int(130 * dim)), max(2, int(r / 70)))
    vmask = (vessels.sum(axis=2) > 0) & (field > 0)
    img[vmask] = vessels[vmask]
    cv2.circle(img, (int(cx - sign * 0.05 * r), int(cy)), int(0.12 * r), (20, 45, int(120 * dim)), -1)   # macula
    cv2.circle(img, (int(dx), int(dy)), int(0.09 * r), (int(170 * dim), int(220 * dim), int(250 * dim)), -1)  # optic disc


def square_black(size=900, disc="right") -> np.ndarray:
    img = np.zeros((size, size, 3), np.uint8)
    draw_fundus(img, size / 2, size / 2, size * 0.47, disc=disc)
    return img


def white_page(w=1754, h=1240, printed_backgrounds=True) -> np.ndarray:
    img = np.full((h, w, 3), 255, np.uint8)
    for cx, disc in ((470, "right"), (1284, "left")):
        if printed_backgrounds:
            cv2.rectangle(img, (cx - 400, 220), (cx + 400, 1020), (0, 0, 0), -1)
        draw_fundus(img, cx, 620, 380, disc=disc)
    for y in (60, 100, 140, 1100, 1150):   # fake printed text / header lines
        cv2.rectangle(img, (80, y), (900, y + 18), (30, 30, 30), -1)
    cv2.putText(img, "OD", (440, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    return img


def wide_two(w=1936, h=1048) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    draw_fundus(img, 478, 524, 470, disc="right", clip=0.86)
    draw_fundus(img, 1458, 524, 470, disc="left", clip=0.86)   # 10 px gap between the two fields
    return img


def external_eye(w=1200, h=800) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (120, 150, 205)   # skin
    rng = np.random.default_rng(1)
    img = (img + rng.normal(0, 6, img.shape)).clip(0, 255).astype(np.uint8)
    cv2.ellipse(img, (600, 400), (330, 150), 0, 0, 360, (235, 240, 245), -1)   # sclera
    cv2.circle(img, (600, 400), 130, (60, 80, 70), -1)                        # iris
    cv2.circle(img, (600, 400), 50, (10, 10, 10), -1)                         # pupil
    cv2.ellipse(img, (600, 400), (340, 160), 0, 180, 360, (60, 70, 110), 6)     # lid
    return img


SCENES = {
    "study1/square_od.jpg": (lambda: square_black(disc="right"), "OD"),
    "study1/square_os.jpg": (lambda: square_black(disc="left"), "OS"),
    "study2/page_ods.jpg": (white_page, "FF ODS"),
    "study2/page_plain_ods.jpg": (lambda: white_page(printed_backgrounds=False), "ODS"),
    "study3/wide_ods.jpg": (wide_two, "ODS"),
    "study4/eye_photo.jpg": (external_eye, "OD"),
}


def write_dataset(root: Path) -> Path:
    """Write the scenes as <study>/<name>.jpg with DICOM-JSON sidecars holding only a SeriesDescription
    (plus a dummy patient name, to prove the code never copies it)."""
    for rel, (make, series) in SCENES.items():
        path = Path(root) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", make(), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(path))
        sidecar = {"0008103E": {"vr": "LO", "Value": [series]}, "00100010": {"vr": "PN", "Value": [{"Alphabetic": "DUMMY^PATIENT"}]}}
        path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return Path(root)
