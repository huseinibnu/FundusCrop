"""Classical fundus-field detector (no model needed).

A colour fundus photo (CFP) is a bright, reddish, roughly circular field. It sits either on a black
camera background or on a white report page, sometimes clipped at the top/bottom by the camera mask,
and sometimes two fields touch side by side (ODS). The detector:

1. builds a "reddish tissue" mask (works on black and on white backgrounds, ignores grey/black text),
2. takes large blobs, splitting side-by-side blobs at an empty column,
3. fits a circle robustly (ignoring the image border and straight clip edges),
4. scores how disk-like the blob is: coverage of the circle and spill outside it.

All work happens on a downscaled copy (``WORK_SIDE``); results are converted to original pixels.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
from PIL import Image

WORK_SIDE = 1024
MIN_BLOB_FRACTION = 0.03     # blobs smaller than 3% of the image are ignored
MIN_COVERAGE = 0.80          # share of the fitted circle (inside the image) that is fundus tissue
MAX_SPILL = 0.15             # share of the blob that lies outside the fitted circle
MIN_RADIUS_FRACTION = 0.10   # radius relative to the shorter image side
MIN_ARC_SUPPORT = 0.45       # share of the circle outline that must be a visible round edge
CONFIDENT_SCORE = 0.85       # below this a field is accepted but sent to review
NON_FUNDUS_WHITE = 0.08      # bright-white share inside a field (sclera, paper) that looks wrong for a CFP
DISC_OFFSET = 0.12           # optic disc must sit this far (x radius) from the centre to guess a side
MIN_RED_DOMINANCE = 0.6      # share of red-dominant pixels inside a field (rejects iris, red-free, grey scans)
DARK_FIELD = 60              # mean brightness below this is flagged as a dark (possibly unusable) photo


@dataclass
class Field:
    cx: float
    cy: float
    r: float
    score: float
    coverage: float
    spill: float
    clipped: bool
    method: str = "classic"
    disc_side: str | None = None          # "left" / "right": brightest spot (optic disc) relative to the centre
    laterality_guess: str | None = None   # OD when the disc is on the right of the photo, OS when on the left
    white_fraction: float = 0.0
    red_dominance: float = 0.0
    brightness: float = 0.0                # mean of the brightest channel inside the field (0-255)

    def to_dict(self) -> dict:
        data = asdict(self)
        for key in ("cx", "cy", "r", "brightness"):
            data[key] = round(data[key], 1)
        for key in ("score", "coverage", "spill", "white_fraction", "red_dominance"):
            data[key] = round(data[key], 3)
        return data


@dataclass
class Detection:
    fields: list[Field]
    candidates: list[tuple[int, int, int, int]]   # blob boxes (working pixels)
    rect_like: bool                               # a big, rectangular reddish photo (not a round field)
    background: str                               # black / white / none
    work_shape: tuple[int, int]
    metrics: dict = field(default_factory=dict)


# ----- image loading -------------------------------------------------------------------------------
def read_bgr(path) -> np.ndarray:
    """Full-resolution BGR image; works with non-ASCII Windows paths (cv2.imread does not)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image could not be decoded.")
    return image


def read_working(path, side: int = WORK_SIDE) -> tuple[np.ndarray, tuple[int, int]]:
    """Downscaled BGR copy (longest side ~``side``) plus the original (width, height)."""
    with Image.open(path) as im:
        width, height = im.size
    flag = cv2.IMREAD_COLOR
    for factor, reduced in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
        if max(width, height) // factor >= side:
            flag = reduced
            break
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flag)
    if image is None:
        raise ValueError("Image could not be decoded.")
    longest = max(image.shape[:2])
    if longest > side * 1.25:
        f = side / longest
        image = cv2.resize(image, (round(image.shape[1] * f), round(image.shape[0] * f)), interpolation=cv2.INTER_AREA)
    return image, (width, height)


# ----- masks and blobs -----------------------------------------------------------------------------
def _odd(n: int) -> int:
    return n if n % 2 else n + 1


def fundus_mask(image: np.ndarray) -> np.ndarray:
    """Reddish tissue: red clearly above blue, not near-white paper, not black background, not grey text."""
    blur = cv2.GaussianBlur(image, (5, 5), 0).astype(np.int16)
    b, g, r = blur[..., 0], blur[..., 1], blur[..., 2]
    paper = (b > 225) & (g > 225) & (r > 225)
    return (((r - b) > 20) & (r > 35) & ~paper).astype(np.uint8) * 255


def brightness_mask(image: np.ndarray) -> np.ndarray:
    """Fallback for under-exposed photos: anything clearly brighter than the black background (Otsu)."""
    v = cv2.GaussianBlur(image.max(axis=2), (5, 5), 0)
    otsu, _ = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (v > max(8.0, otsu * 0.6)).astype(np.uint8) * 255


def background_kind(image: np.ndarray) -> str:
    white = float((image.min(axis=2) > 230).mean())
    black = float((image.max(axis=2) < 18).mean())
    return "white" if white > 0.25 else "black" if black > 0.08 else "none"


def _split_side_by_side(blob: np.ndarray, raw: np.ndarray) -> list[np.ndarray]:
    """Two fields that touch become one blob after closing; cut it at an (almost) empty column."""
    x, y, w, h = cv2.boundingRect(blob)
    if w < 1.4 * h:
        return [blob]
    cols = ((raw[y:y + h, x:x + w] > 0) & (blob[y:y + h, x:x + w] > 0)).mean(axis=0)
    lo, hi = int(w * 0.3), int(w * 0.7)
    j = lo + int(np.argmin(cols[lo:hi]))
    if cols[j] > 0.15 * cols.max():
        return [blob]
    left, right = blob.copy(), blob.copy()
    left[:, x + j:] = 0
    right[:, :x + j + 1] = 0
    return [part for part in (left, right) if cv2.countNonZero(part) > 0]


def blobs(mask: np.ndarray) -> list[np.ndarray]:
    h, w = mask.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_odd(max(5, min(h, w) // 60)),) * 2)
    cleaned = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for contour in contours:
        if cv2.contourArea(contour) < MIN_BLOB_FRACTION * h * w:
            continue
        filled = np.zeros_like(mask)
        cv2.drawContours(filled, [contour], -1, 255, thickness=cv2.FILLED)   # fills vessels, macula, holes
        out.extend(_split_side_by_side(filled, mask))
    return out


# ----- circle fitting and scoring ------------------------------------------------------------------
def _lsq_circle(points: np.ndarray) -> tuple[float, float, float]:
    x, y = points[:, 0], points[:, 1]
    a = np.column_stack([x, y, np.ones_like(x)])
    sol, *_ = np.linalg.lstsq(a, x * x + y * y, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    return cx, cy, math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-6))


def fit_circle(blob: np.ndarray) -> tuple[float, float, float, float]:
    """Circle through the blob outline, ignoring the image border and straight camera-clip edges.

    Returns (cx, cy, r, arc_support): arc_support is the share of the circle's circumference that is
    backed by real outline points - a round field has a lot, a frame-filling photo has almost none.
    """
    h, w = blob.shape
    contours, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    (cx, cy), r = cv2.minEnclosingCircle(contour)   # exact for a disk cut by straight lines
    points = contour.reshape(-1, 2).astype(np.float64)
    on_border = (points[:, 0] <= 1) | (points[:, 1] <= 1) | (points[:, 0] >= w - 2) | (points[:, 1] >= h - 2)
    outline = points = points[~on_border]
    for tolerance in (0.08, 0.04, 0.02):
        if len(points) < 20:
            break
        residual = np.abs(np.hypot(points[:, 0] - cx, points[:, 1] - cy) - r)
        inliers = points[residual < max(1.5, tolerance * r)]
        if len(inliers) < max(20, 0.25 * len(points)):
            break
        cx, cy, r = _lsq_circle(inliers)
        points = inliers
    if len(outline):
        on_circle = np.abs(np.hypot(outline[:, 0] - cx, outline[:, 1] - cy) - r) < max(1.5, 0.03 * r)
        # Outline points are ~1 px apart (diagonal steps are ~1.4 px), so count / circumference ~ arc share.
        support = min(1.0, float(on_circle.sum()) * 1.1 / (2 * math.pi * max(r, 1)))
    else:
        support = 0.0
    return float(cx), float(cy), float(r), support


def score_blob(blob: np.ndarray, cx: float, cy: float, r: float) -> tuple[float, float, bool]:
    h, w = blob.shape
    circle = np.zeros_like(blob)
    cv2.circle(circle, (round(cx), round(cy)), max(1, round(r)), 255, thickness=cv2.FILLED)
    inside, tissue = circle > 0, blob > 0
    coverage = float((tissue & inside).sum()) / max(int(inside.sum()), 1)
    spill = float((tissue & ~inside).sum()) / max(int(tissue.sum()), 1)
    clipped = cx - r < -1 or cy - r < -1 or cx + r > w + 1 or cy + r > h + 1
    return coverage, spill, clipped


def optic_disc_side(image: np.ndarray, cx: float, cy: float, r: float) -> str | None:
    """Brightest smooth spot inside the field (the optic disc) - left or right of the centre."""
    green = cv2.GaussianBlur(image[..., 1], (0, 0), sigmaX=max(2.0, r / 12))
    mask = np.zeros(green.shape, np.uint8)
    cv2.circle(mask, (round(cx), round(cy)), max(1, round(r * 0.85)), 255, thickness=cv2.FILLED)
    _, _, _, (x, _) = cv2.minMaxLoc(green, mask=mask)
    dx = (x - cx) / r
    return None if abs(dx) < DISC_OFFSET else ("right" if dx > 0 else "left")


def _inside(image: np.ndarray, cx: float, cy: float, r: float) -> np.ndarray:
    """Pixels (N x 3, BGR) inside 90% of the circle."""
    mask = np.zeros(image.shape[:2], np.uint8)
    cv2.circle(mask, (round(cx), round(cy)), max(1, round(r * 0.9)), 255, thickness=cv2.FILLED)
    return image[mask > 0]


def white_fraction(pixels: np.ndarray) -> float:
    return float((pixels.min(axis=1) > 200).mean()) if len(pixels) else 0.0


def red_dominance(pixels: np.ndarray) -> float:
    """Share of non-black pixels whose colour is red-dominant (fundus tissue). Iris, sclera, red-free
    (green/grey) photos and grey scans score low; dim but colour fundus photos still score high."""
    lit = pixels[pixels.max(axis=1) >= 8].astype(np.int16)
    if not len(lit):
        return 0.0
    b, g, r = lit[:, 0], lit[:, 1], lit[:, 2]
    return float(((r >= g) & (r * 10 >= b * 13)).mean())


def brightness(pixels: np.ndarray) -> float:
    return float(pixels.max(axis=1).mean()) if len(pixels) else 0.0


def field_from_blob(image: np.ndarray, blob: np.ndarray, method: str) -> Field | None:
    h, w = blob.shape
    cx, cy, r, support = fit_circle(blob)
    if r < MIN_RADIUS_FRACTION * min(h, w) or not (0 <= cx < w and 0 <= cy < h) or support < MIN_ARC_SUPPORT:
        return None
    coverage, spill, clipped = score_blob(blob, cx, cy, r)
    if coverage < MIN_COVERAGE or spill > MAX_SPILL:
        return None
    pixels = _inside(image, cx, cy, r)
    redness = red_dominance(pixels)
    if redness < MIN_RED_DOMINANCE:
        return None
    side = optic_disc_side(image, cx, cy, r)
    return Field(cx=cx, cy=cy, r=r, score=coverage * (1 - spill), coverage=coverage, spill=spill, clipped=clipped,
                 method=method, disc_side=side, laterality_guess={"right": "OD", "left": "OS"}.get(side),
                 white_fraction=white_fraction(pixels), red_dominance=redness, brightness=brightness(pixels))


def dedupe(fields: list[Field]) -> list[Field]:
    """Drop fields whose centre lies inside a better field (the same eye found twice)."""
    kept: list[Field] = []
    for item in sorted(fields, key=lambda f: -f.score):
        if all(math.hypot(item.cx - k.cx, item.cy - k.cy) > 0.5 * max(item.r, k.r) for k in kept):
            kept.append(item)
    return sorted(kept, key=lambda f: (f.cx, f.cy))   # left to right, as on the page


def detect(image: np.ndarray) -> Detection:
    """Detect fundus fields on a working-size BGR image (coordinates in working pixels)."""
    mask = fundus_mask(image)
    found, candidates, rect_like = [], [], False

    def scan(source: np.ndarray) -> None:
        nonlocal rect_like
        for blob in blobs(source):
            x, y, w, h = cv2.boundingRect(blob)
            if (x, y, w, h) not in candidates:
                candidates.append((x, y, w, h))
            item = field_from_blob(image, blob, "classic")
            if item:
                found.append(item)
            elif cv2.countNonZero(blob) / (w * h) > 0.92 and w * h > 0.15 * source.size:
                rect_like = True

    scan(mask)
    if not found:
        scan(brightness_mask(image))   # dim photos: tissue too dark for the absolute reddish threshold
    return Detection(fields=dedupe(found), candidates=candidates, rect_like=rect_like,
                     background=background_kind(image), work_shape=image.shape[:2],
                     metrics={"tissue_fraction": round(float((mask > 0).mean()), 3)})


def to_original(item: Field, work_shape: tuple[int, int], size: tuple[int, int]) -> Field:
    sx, sy = size[0] / work_shape[1], size[1] / work_shape[0]
    return Field(**{**asdict(item), "cx": item.cx * sx, "cy": item.cy * sy, "r": item.r * (sx + sy) / 2})
