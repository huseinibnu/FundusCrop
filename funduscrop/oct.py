"""OCT batch crop: take the foveal B-scans (horizontal and vertical) out of Nidek RS-3000 exports, OCTID style.

    python -m funduscrop.oct --input <folder> --out output/semua/oct [--size 0] [--workers N]

Two kinds of image are recognised:
    report   printed "MACULA MAP X-Y" report (white page, blue title bar, e.g. 3165x2072).
             horizontal B-scan: panel bottom-left, under the thickness map
             vertical B-scan:   panel right of the map, behind the thin yellow separator line
    screen   screen capture of the viewer's Macula tab (black UI, e.g. 1340x920).
             horizontal B-scan: panel with the thin green frame, bottom-left
             vertical B-scan:   black panel right of the map, up to the flat grey of the UI
    report   printed "DISC MAP" report (one eye, or "Both": R left, L right), per eye:
             _disc_bscan_h / _disc_bscan_v: line scans through the optic disc; _disc_circle: the circular
             scan around the disc, shown unrolled under the TSNIT graph
Everything else (ACA LINE and CORNEA LINE: anterior segment; unknown layouts) is listed in rekonsiliasi.html.

The crop follows the panel border of the original export. The vertical B-scan is turned 90 degrees
clockwise so that, like the horizontal one, the vitreous is on top and the retina runs left-right.

Cleaning (the result is grayscale, like OCTID); nothing is cut off except where noted:
    - the label "HD (5/5) Regular Retinal Intensity +5" and the coloured triangle are inpainted
    - screen captures: the "Intensity / Full Size" buttons are filled with vitreous-like noise;
      the "Cross / Positive" buttons cover the retina at the left edge -> those columns are cut off
      (cut_left in the manifest; only this case cuts anything)

Eye (OD/OS): the image decides, the JSON only supports
    report  the "L"/"R" letter printed under the title bar (shape check, no OCR, header untouched);
            a JSON that says otherwise -> eye_conflict
    screen  the letter there is ~7 px high, too small to read reliably -> OD/OS from the JSON;
            no JSON -> eye_unknown (perlu_dicek, named _x_)

Output (inside --out), see outputs.py:
    crop/               <folder>_od_bscan_h.png, _od_bscan_v.png, _od_disc_... (grayscale)
    perlu_dicek/        same naming; look through them and move the good ones into crop/
    rekonsiliasi.html   source images that were not pulled out, and why
    _program/           manifest.csv, bukan_target.csv, summary.json, progress.jsonl (leave alone)

Privacy: only the panel pixels, the L/R letter and tag 0008103E are used. The patient header is never
read, cropped or copied.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .autocrop import base_name, group_by_folder
from .reconcile import print_summary, reconcile
from .dataset import iter_images, resolve_inside, series_description, series_laterality
from .detect import read_bgr

from .outputs import CLEAN, INTERNAL, PROGRESS, REVIEW, prepare  # noqa: E402
VERSION = 5          # bump whenever names or cleaning change; older results in --out are then redone


def _progress_version(progress: Path) -> int | None:
    """Program version that wrote the first entry of progress.jsonl (None for the first version)."""
    for line in progress.read_text(encoding="utf-8").splitlines():
        try:
            return json.loads(line).get("version")
        except ValueError:
            continue
    return VERSION   # empty file: nothing to redo

# --- printed report layout (fractions of the page; measured on RS-3000 Advance exports) ---------------
REPORT_MIN_WHITE = 0.20                       # a printed page is mostly white
TITLE_ROWS = (0.09, 0.20)                     # blue title bar lies in this band
H_PANEL = (0.0483, 0.744, 0.3836, 1.0)        # horizontal B-scan: x0, y0, x1, y1
V_PANEL = (0.39, 0.25, 0.55, 0.73)            # area inside the vertical B-scan (layout check)
SEPARATOR_COLS = (0.375, 0.395)               # thin yellow line between the map and the vertical B-scan
# --- panel cleaning ---------------------------------------------------------------------------------
LABEL_BAND = 0.075                            # top fraction of the panel holding the overlay label
LABEL_WIDTH = 0.6                             # ... and the left fraction (the label never runs further)
COLOUR_SAT = 60                               # overlay colours are saturated; OCT pixels are grey
RETINA_LEVEL = 90                             # smoothed brightness of the retinal layers
BUTTON_ICON_PX = 30                           # coloured icon pixels that prove a viewer button is there
MIN_RETINA_COLUMNS = 0.6                      # fraction of columns that must cross a retinal layer


@dataclass
class Panel:
    scan: str                                 # "h", "v" (macula), "disc_h", "disc_v", "disc_circle", "" (unknown)
    box: tuple[int, int, int, int]            # x0, y0, x1, y1 (exclusive) in the original image
    eye: str | None = None                    # set when one page holds both eyes ("Both" layouts)


# file name part per scan type
SCAN_NAMES = {"h": "bscan_h", "v": "bscan_v", "disc_h": "disc_bscan_h", "disc_v": "disc_bscan_v",
              "disc_circle": "disc_circle", "": "bscan"}
VERTICAL_SCANS = {"v", "disc_v"}              # turned 90 degrees clockwise so the vitreous is on top


@dataclass
class Found:
    layout: str                               # "report" or "screen"
    panels: list[Panel] = field(default_factory=list)
    eye: str | None = None                    # "OD"/"OS" from the printed letter (report only)


# ----------------------------------------------------------------------------------------------------
# Finding the panel
# ----------------------------------------------------------------------------------------------------
def title_bar(hsv: np.ndarray) -> tuple[int, int] | None:
    """First and last row of the blue title bar of a printed report."""
    h, w = hsv.shape[:2]
    lo, hi = int(TITLE_ROWS[0] * h), int(TITLE_ROWS[1] * h)
    band = hsv[lo:hi, : w // 2]
    blue = (band[..., 0] > 100) & (band[..., 0] < 130) & (band[..., 1] > 150)
    rows = np.where(blue.mean(axis=1) > 0.8)[0]
    if len(rows) < 0.02 * h:
        return None
    return lo + int(rows.min()), lo + int(rows.max())


def report_eye(gray: np.ndarray, title_bottom: int) -> str | None:
    """Read the single 'L' or 'R' printed at the left under the title bar.

    An 'R' has ink in the upper-right quarter of its box (the bowl), an 'L' has none. "Both" (several
    letters) or anything unclear gives None."""
    h, w = gray.shape
    zone = (gray[title_bottom + 5: title_bottom + 5 + int(0.055 * h), : int(0.03 * w)] < 110).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(zone)
    letters = [s for s in stats[1:] if s[4] > 0.000005 * h * w and s[3] > 0.006 * h]
    if len(letters) != 1:
        return None
    x, y, bw, bh, _ = letters[0]
    upper_right = zone[y: y + bh // 2, x + bw // 2: x + bw].mean()
    if upper_right > 0.25:
        return "OD"
    if upper_right < 0.08:
        return "OS"
    return None


def _first(values, condition) -> int | None:
    for v in values:
        if condition(v):
            return v
    return None


def find_report_panels(bgr: np.ndarray) -> tuple[Found | None, str]:
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    title = title_bar(hsv)
    if title is None:
        return find_generic_panels(bgr)
    sat, white = hsv[..., 1], gray > 225

    # vertical B-scan next to the map: grey and not white -> this is the macula map layout
    vx0, vy0, vx1, vy1 = (int(V_PANEL[0] * w), int(V_PANEL[1] * h), int(V_PANEL[2] * w), int(V_PANEL[3] * h))
    vertical_grey = float(((sat[vy0:vy1, vx0:vx1] < 40) & ~white[vy0:vy1, vx0:vx1]).mean())
    if vertical_grey < 0.7:
        return find_disc_panels(bgr, gray, hsv, title)

    x0, y0, x1 = int(H_PANEL[0] * w), int(H_PANEL[1] * h), int(H_PANEL[2] * w)
    # top edge: where the coloured thickness map stops
    row_sat = sat[:, x0 + 10: x1 - 10].mean(axis=1)
    window = range(max(4, y0 - int(0.02 * h)), min(h - 4, y0 + int(0.02 * h)))
    top = max(window, key=lambda r: row_sat[r - 3: r].mean() - row_sat[r: r + 3].mean())
    # bottom edge: last row that is not white
    row_white = white[:, x0:x1].mean(axis=1)
    bottom = _first(range(h - 1, top, -1), lambda r: row_white[r] < 0.5)
    if bottom is None or bottom - top < 0.1 * h:
        return None, "report_panel_not_found"
    # left / right edges: white margin -> panel
    col_white = white[top + (bottom - top) // 10: bottom - (bottom - top) // 10].mean(axis=0)
    left = _first(range(int(0.035 * w), int(0.065 * w)), lambda c: col_white[c] < 0.5)
    right = _first(range(int(0.40 * w), int(0.37 * w), -1), lambda c: col_white[c] < 0.5)
    if left is None or right is None:
        return None, "report_panel_edges_not_found"
    box = (left, top, right + 1, bottom + 1)
    pw, ph = box[2] - box[0], box[3] - box[1]
    if not 1.4 <= pw / ph <= 2.8:
        return None, "report_panel_bad_shape"
    inner = (slice(top + int(LABEL_BAND * ph), bottom - int(0.12 * ph)), slice(left, right - int(0.08 * pw)))
    if float(((sat[inner] < 40) & ~white[inner]).mean()) < 0.9:
        return None, "report_panel_not_grey"
    found = Found("report", [Panel("h", box)], report_eye(gray, title[1]))
    vbox = _report_vertical(hsv, white, h_top=top, title_bottom=title[1])
    if vbox is not None:
        found.panels.append(Panel("v", vbox))
    return found, ""


def find_disc_panels(bgr: np.ndarray, gray: np.ndarray, hsv: np.ndarray, title: tuple[int, int]) -> tuple[Found | None, str]:
    """DISC MAP report (one eye, or "Both" with R left and L right). Per eye three B-scans:
        disc_circle  the circular scan around the optic disc, shown unrolled (wide, under the TSNIT graph)
        disc_h       horizontal line scan through the disc (under the small thickness map)
        disc_v       vertical line scan through the disc (right of that map)
    They are told apart by shape: dark, filled, grey blocks of a known width:height ratio.
    Pages with none of them (e.g. ACA LINE: anterior segment) are not a target."""
    h, w = gray.shape
    mask = ((hsv[..., 1] < 40) & (gray < 215)).astype(np.uint8)
    mask[: title[1] + int(0.04 * h)] = 0                       # never look at the header area
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))   # bridges the thin orange cursor lines
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    letter = report_eye(gray, title[1])
    best: dict[tuple[str | None, str], tuple[int, Panel]] = {}
    for x, y, bw, bh, area in stats[1:]:
        if bw * bh < 0.004 * w * h or area / (bw * bh) < 0.85 or gray[y: y + bh, x: x + bw].mean() > 100:
            continue
        aspect = bw / bh
        kind = "disc_circle" if 3.0 <= aspect <= 5.0 else "disc_h" if 1.7 <= aspect <= 2.4 else "disc_v" if 0.4 <= aspect <= 0.6 else None
        if kind is None:
            continue
        block = gray[y: y + bh, x: x + bw]
        if retina_columns(cv2.rotate(block, cv2.ROTATE_90_CLOCKWISE) if kind == "disc_v" else block) < MIN_RETINA_COLUMNS:
            continue
        eye = None if letter else ("OD" if x + bw / 2 < w / 2 else "OS")   # "Both": R on the left, L on the right
        key = (eye, kind)
        if key not in best or bw * bh > best[key][0]:
            best[key] = (bw * bh, Panel(kind, (int(x), int(y), int(x + bw), int(y + bh)), eye))
    panels = [panel for _, panel in sorted(best.values(), key=lambda v: (v[1].eye or "", v[1].box[1], v[1].box[0]))]
    if not panels:
        return None, "report_no_retina_bscan"
    if letter is None and len({p.eye for p in panels}) == 1:
        for panel in panels:                                   # one eye but its letter unreadable: side says nothing
            panel.eye = None
    return Found("report_disc", panels, letter), ""


def _report_vertical(hsv: np.ndarray, white: np.ndarray, *, h_top: int, title_bottom: int) -> tuple[int, int, int, int] | None:
    """The vertical B-scan starts right after the thin light separator line and ends at the white margin."""
    h, w = white.shape
    band = slice(h_top - int(0.45 * h), h_top - int(0.05 * h))
    c0, c1 = int(SEPARATOR_COLS[0] * w), int(SEPARATOR_COLS[1] * w)
    brightness = np.median(hsv[band, c0:c1, 2], axis=0)      # the line is the one bright column between map and panel
    if brightness.max() < 180:
        return None
    x0 = c0 + int(np.argmax(brightness))
    while x0 < c1 and brightness[x0 - c0] >= 180:
        x0 += 1
    col_white = white[band].mean(axis=0)
    x1 = _first(range(x0 + int(0.1 * w), min(w, x0 + int(0.3 * w))), lambda c: col_white[c] > 0.5)
    if x1 is None:
        return None
    row_white = white[:, x0 + 20: x1 - 20].mean(axis=1)
    top = _first(range(title_bottom + 10, h_top), lambda r: row_white[r] < 0.5)
    if top is None:
        return None
    bottom = _first(range(top + int(0.2 * h), h_top + 1), lambda r: row_white[r] > 0.5)
    if bottom is None:
        return None
    pw, ph = x1 - x0, bottom - top
    inner = (slice(top + int(0.1 * ph), bottom - int(0.1 * ph)), slice(x0 + int(LABEL_BAND * pw), x1 - int(0.1 * pw)))
    grey = float(((hsv[..., 1][inner] < 40) & ~white[inner]).mean())
    return (x0, top, x1, bottom) if 0.35 <= pw / ph <= 0.75 and grey >= 0.85 else None


def find_generic_panels(bgr: np.ndarray) -> tuple[Found | None, str]:
    """Printed page of an unknown device/layout: every grey, wide, filled block that holds a retinal band.

    The scan direction cannot be known from the layout, so the result is named ..._bscan.png and always
    goes to perlu_dicek (flag unknown_layout) for a look."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    mask = ((hsv[..., 1] < 40) & (gray < 215)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    panels, photos = [], []
    for x, y, bw, bh, area in stats[1:]:
        if bw * bh < 0.015 * w * h or area / (bw * bh) < 0.9:
            continue
        if 0.8 <= bw / bh <= 1.25:
            photos.append((x, y, bw, bh))             # square grey block: the IR/SLO photo with the scan line
        elif 1.6 <= bw / bh <= 4.0 and retina_columns(gray[y: y + bh, x: x + bw]) >= MIN_RETINA_COLUMNS:
            panels.append(Panel("", (int(x), int(y), int(x + bw), int(y + bh))))
    if not panels:
        return None, "unknown_layout_no_bscan"
    if len(panels) == 1 and len(photos) == 1:
        panels[0].scan = scan_line_direction(hsv, photos[0])
    return Found("generic", panels), ""


def scan_line_direction(hsv: np.ndarray, photo: tuple[int, int, int, int]) -> str:
    """Direction of the green scan arrow drawn on the IR photo: "h", "v", or "" when unclear."""
    x, y, bw, bh = photo
    sub = hsv[y: y + bh, x: x + bw]
    ys, xs = np.nonzero((sub[..., 0] > 35) & (sub[..., 0] < 90) & (sub[..., 1] > 100) & (sub[..., 2] > 100))
    if len(xs) < 0.0005 * bw * bh:
        return ""
    width, height = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    if width >= 3 * height and width > 0.2 * bw:
        return "h"
    if height >= 3 * width and height > 0.2 * bh:
        return "v"
    return ""


def _runs(indices: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for i in indices:
        if runs and i == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], int(i))
        else:
            runs.append((int(i), int(i)))
    return runs


def _triangle(hsv: np.ndarray, hue: tuple[int, int], pick) -> tuple[int, int, int, int] | None:
    """The small filled marker triangle of a B-scan panel (cyan: horizontal, magenta: vertical)."""
    h, w = hsv.shape[:2]
    m = ((hsv[..., 0] >= hue[0]) & (hsv[..., 0] <= hue[1]) & (hsv[..., 1] > 150) & (hsv[..., 2] > 150)).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    size = (0.009 * w, 0.02 * w)                              # ~17 px on a 1340 px wide capture
    found = [(int(x), int(y), int(x + bw), int(y + bh)) for x, y, bw, bh, a in stats[1:]
             if size[0] <= bw <= size[1] and size[0] <= bh <= size[1] and 0.45 <= a / (bw * bh) <= 0.75 and x < 0.6 * w]
    return pick(found) if found else None


def _screen_walls(gray: np.ndarray, sat: np.ndarray, ui: int):
    """Tests for the border of a panel: a row/column stretch that is the flat UI grey, or a coloured line."""
    def wall(pixels: np.ndarray, colour: np.ndarray) -> bool:
        flat = pixels.std() < 4 and abs(float(np.median(pixels)) - ui) <= 3     # UI grey (B-scan speckle is never this flat)
        return bool(flat or (colour > 80).mean() > 0.6)
    col = lambda c, r0, r1: wall(gray[r0:r1, c], sat[r0:r1, c])
    row = lambda r, c0, c1: wall(gray[r, c0:c1], sat[r, c0:c1])
    return col, row


def _screen_by_triangles(bgr: np.ndarray) -> Found | None:
    """Macula tab, whichever panel is selected (the green frame moves with the selection): start at the
    cyan / magenta marker triangle in the bottom-right corner of each B-scan and walk outwards to the
    flat UI grey or a coloured frame line."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sat = np.where(hsv[..., 2] > 80, hsv[..., 1], 0)     # dark pixels have meaningless (noisy) saturation
    ui = int(np.argmax(np.bincount(gray.ravel())))
    col, row = _screen_walls(gray, sat, ui)
    cyan = _triangle(hsv, (80, 100), lambda t: max(t, key=lambda b: b[3]))          # lowest one
    magenta = _triangle(hsv, (140, 165), lambda t: max(t, key=lambda b: b[2]))      # rightmost one
    if cyan is None or magenta is None:
        return None
    def outwards(tri):
        """Right, bottom and left edge around a marker triangle. Measured beside the triangle, never through
        it: the rows just above it (left/right) and the columns just left of it (bottom)."""
        tx0, ty0, tx1, ty1 = tri
        rows = (max(0, ty0 - 30), ty0 - 3)
        right = _first(range(tx1, min(w, tx1 + 40)), lambda c: col(c, *rows))
        bottom = _first(range(ty1 - 2, min(h, ty1 + 40)), lambda r: row(r, max(0, tx0 - 150), tx0 - 3))
        left = _first(range(tx0 - 3, 0, -1), lambda c: col(c, *rows))
        return right, bottom, left

    # horizontal B-scan
    right, bottom, left = outwards(cyan)
    if None in (right, bottom, left):
        return None
    top = _first(range(cyan[1] - 3, 0, -1), lambda r: row(r, left + 5, right - 5))
    if top is None:
        return None
    hbox = (left + 1, top + 1, right, bottom)
    # vertical B-scan: right / top / bottom by the UI grey; left = right edge of the horizontal panel,
    # past any frame line
    right, bottom, _ = outwards(magenta)
    if right is None or bottom is None:
        return None
    top = _first(range(magenta[1] - 3, 0, -1), lambda r: row(r, max(0, right - 100), right - 5))
    if top is None:
        return None
    # left: right after the last border line (frame / map edge) around the horizontal panel's right edge
    span = slice(top + 1, bottom)
    lines = [c for c in range(hbox[2] - 3, min(w, hbox[2] + 12))
             if (sat[span, c] > 80).mean() >= 0.5 or np.median(gray[span, c]) > 150]
    left = max(lines) + 1 if lines else hbox[2]
    if top is None or left is None:
        return None
    vbox = (left, top + 1, right, bottom)
    hw, hh = hbox[2] - hbox[0], hbox[3] - hbox[1]
    vw, vh = vbox[2] - vbox[0], vbox[3] - vbox[1]
    if not (1.5 <= hw / hh <= 3.0 and 0.3 <= vw / vh <= 0.75 and abs(vh - hw) < 0.15 * hw):
        return None
    return Found("screen", [Panel("h", hbox), Panel("v", vbox)])


def find_screen_panels(bgr: np.ndarray) -> tuple[Found | None, str]:
    """Horizontal B-scan: the panel with the cyan marker (or, as a fallback, the thin green frame).
    Vertical B-scan: the panel with the magenta marker, right of the map, up to the flat UI grey."""
    found = _screen_by_triangles(bgr)
    if found is not None:
        return found, ""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = (hsv[..., 0] > 35) & (hsv[..., 0] < 90) & (hsv[..., 1] > 80) & (hsv[..., 2] > 80)
    left_half = green[:, : w // 2]
    rows = np.where(left_half.sum(axis=1) > 0.2 * w)[0]
    thin = [r for r in _runs(rows) if r[1] - r[0] <= 6 and r[0] > 0.45 * h]
    best = None
    for i, top in enumerate(thin):
        for bottom in thin[i + 1:]:
            y0, y1 = top[1] + 1, bottom[0]
            if y1 - y0 < 0.12 * h:
                continue
            cols = np.where(green[y0 + 2: y1 - 2, : w // 2].mean(axis=0) > 0.9)[0]
            if len(cols) < 2 or cols.max() - cols.min() < 0.2 * w:
                continue
            x0, x1 = int(cols.min()) + 1, int(cols.max())
            # the frame line itself can be 2-3 px wide
            while x0 < x1 and green[(y0 + y1) // 2, x0]:
                x0 += 1
            while x1 > x0 and green[(y0 + y1) // 2, x1 - 1]:
                x1 -= 1
            x0, y0, x1, y1 = x0 + 2, y0 + 2, x1 - 2, y1 - 2     # stay clear of the frame's soft edge
            aspect = (x1 - x0) / (y1 - y0)
            if 1.5 <= aspect <= 3.0 and (best is None or (x1 - x0) * (y1 - y0) > (best[2] - best[0]) * (best[3] - best[1])):
                best = (x0, y0, x1, y1)
    if best is None:
        return None, "screen_not_macula_bscan"
    found = Found("screen", [Panel("h", best)])
    vbox = _screen_vertical(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), best)
    if vbox is not None:
        found.panels.append(Panel("v", vbox))
    return found, ""


def _screen_vertical(gray: np.ndarray, hbox: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    h, w = gray.shape
    hx0, hy0, hx1, hy1 = hbox
    ui = int(np.argmax(np.bincount(gray.ravel())))           # the flat grey of the viewer's background
    band = gray[max(0, hy0 - int(0.45 * h)): hy0 - int(0.1 * h)].astype(np.float32)
    median = np.median(band, axis=0)
    flat = (np.abs(median - ui) <= 1) & (band.std(axis=0) < 2)
    x0 = _first(range(hx1, min(w, hx1 + 25)), lambda c: median[c] < 100)   # skip the frame line
    if x0 is None:
        return None
    x1 = _first(range(x0 + int(0.1 * w), min(w - 5, x0 + int(0.4 * w))), lambda c: bool(flat[c: c + 5].all()))
    if x1 is None:
        return None
    rows = gray[:, x0 + 10: x1 - 10].astype(np.float32)
    row_flat = (np.abs(np.median(rows, axis=1) - ui) <= 1) & (rows.std(axis=1) < 2)
    # the panel is the longest stretch of rows that are not the flat UI grey (tabs and headers are short)
    runs = _runs(np.where(~row_flat[int(0.1 * h):])[0] + int(0.1 * h))
    if not runs:
        return None
    top, last = max(runs, key=lambda r: r[1] - r[0])
    bottom = last + 1
    pw, ph = x1 - x0, bottom - top
    return (x0, top, x1, bottom) if 0.3 <= pw / ph <= 0.75 else None


def find_panels(bgr: np.ndarray) -> tuple[Found | None, str]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if float((gray > 235).mean()) > REPORT_MIN_WHITE:
        return find_report_panels(bgr)
    return find_screen_panels(bgr)


# ----------------------------------------------------------------------------------------------------
# Cleaning and checking the panel
# ----------------------------------------------------------------------------------------------------
def _vertical_lines(gray: np.ndarray, min_len: int) -> np.ndarray:
    """Mask of long, straight, bright vertical lines (button borders). Speckle never forms them."""
    bright = (gray > 90).astype(np.uint8)
    return cv2.morphologyEx(bright, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, min_len))))


def panel_image(bgr: np.ndarray, panel: Panel) -> np.ndarray:
    """The panel pixels, turned so that the vitreous is on top (vertical scans: 90 degrees clockwise)."""
    x0, y0, x1, y1 = panel.box
    crop = bgr[y0:y1, x0:x1]
    return cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE) if panel.scan in VERTICAL_SCANS else crop


def clean_panel(panel_bgr: np.ndarray, layout: str, scan: str = "h", label_px: int = 0) -> tuple[np.ndarray, dict]:
    """Grayscale B-scan with the viewer's overlays removed. Expects the vitreous on top.

    - the label line (top-left) and coloured marks (triangle, coloured words, icons) are inpainted;
      thin cursor lines (orange crosshair) only along the line itself, so no blurred band is left
    - label_px: minimum height of the label band (the printed label has a fixed size on the page,
      so on small panels it is taller than LABEL_BAND of the panel)
    - screen captures, horizontal panel: the "Intensity / Full Size" buttons are filled with
      vitreous-like noise; the "Cross / Positive" buttons over the left edge are cut off with their columns
    """
    ph, pw = panel_bgr.shape[:2]
    hsv = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2GRAY)
    info = {"cut_left": 0, "buttons_top_right": False}

    colour = ((hsv[..., 1] > COLOUR_SAT) & (hsv[..., 2] > 60)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(colour)
    thin = np.zeros(n, bool)
    for k in range(1, n):
        _, _, bw, bh, _ = stats[k]
        thin[k] = min(bw, bh) <= 8 and max(bw, bh) >= 6 * min(bw, bh)   # a straight cursor line (segment)
    lines = thin[labels].astype(np.uint8)
    blobs = colour & (1 - lines)
    lh, lw = max(int(LABEL_BAND * ph), label_px), int(LABEL_WIDTH * pw)
    label = np.zeros_like(colour)
    # label letters: thin bright strokes (white top-hat). A thick retinal band that reaches the corner is
    # not thin, so it stays untouched
    strokes = cv2.morphologyEx(gray[:lh, :lw], cv2.MORPH_TOPHAT, np.ones((7, 7), np.uint8))
    label[:lh, :lw] = strokes > 50
    marks = (cv2.dilate(blobs | label, np.ones((5, 5), np.uint8), iterations=2)
             | cv2.dilate(lines, np.ones((3, 3), np.uint8), iterations=1))
    buttons = np.zeros_like(marks)
    if layout == "screen" and scan == "h":
        # a button needs straight border lines AND a coloured icon (orange bulb, red arrows): a steep,
        # curved retina (high myopia) can look like a straight line, but it is never coloured
        icons = (hsv[..., 1] > 100) & (hsv[..., 2] > 120)
        lines = _vertical_lines(gray, int(0.15 * ph))
        cols = np.where(lines[:, : int(0.2 * pw)].any(axis=0))[0]
        if len(cols) and icons[int(0.3 * ph): int(0.85 * ph), : int(0.2 * pw)].sum() >= BUTTON_ICON_PX:   # "Cross / Positive"
            info["cut_left"] = int(cols.max()) + 3
        zone_x = int(0.55 * pw)
        top_right = _vertical_lines(gray[: int(0.35 * ph), zone_x:], int(0.08 * ph))
        ys, xs = np.nonzero(top_right)
        if len(xs) and icons[: int(0.35 * ph), zone_x:].sum() >= BUTTON_ICON_PX:   # "Intensity / Full Size"
            buttons[: int(ys.max()) + 4, max(0, zone_x + int(xs.min()) - 4):] = 1
            info["buttons_top_right"] = True
    if buttons.any():
        # vitreous-like noise: statistics of the dark rows beside the buttons
        region = slice(lh, int(0.35 * ph))
        sample = gray[region][buttons[region] == 0]
        sample = sample[sample < np.percentile(sample, 90)] if sample.size else np.array([10.0])
        noise = np.random.default_rng(0).normal(sample.mean(), sample.std() + 1e-3, gray.shape)
        gray = np.where(buttons > 0, np.clip(noise, 0, 255), gray).astype(np.uint8)
        marks[buttons > 0] = 0
    if marks.any():
        filled = cv2.inpaint(gray, marks, 3, cv2.INPAINT_TELEA).astype(np.float32)
        # inpainting is smooth; give the filled pixels the speckle of the untouched pixels around them
        ring = cv2.dilate(marks, np.ones((9, 9), np.uint8)).astype(bool) & ~marks.astype(bool)
        spread = float(np.clip(gray[ring].std(), 2, 20)) if ring.any() else 6.0
        noise = np.random.default_rng(1).normal(0, spread, gray.shape)
        gray = np.where(marks > 0, np.clip(filled + noise, 0, 255), gray).astype(np.uint8)
    return gray[:, info["cut_left"]:], info


def retina_columns(gray: np.ndarray) -> float:
    """Fraction of columns that cross a bright retinal layer (after smoothing away speckle)."""
    smooth = cv2.blur(gray, (15, 9))
    return float((smooth.max(axis=0) > RETINA_LEVEL).mean())


def to_square(gray: np.ndarray, size: int) -> np.ndarray:
    """Pad with black to a square (B-scan centred) and resize to size x size."""
    h, w = gray.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    square = cv2.copyMakeBorder(gray, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=0)
    return cv2.resize(square, (size, size), interpolation=cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)


# ----------------------------------------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------------------------------------
def process_image(root: Path, rel: str) -> tuple[dict, list[tuple[dict, np.ndarray]]]:
    """Find, clean and check the B-scans of one image. Returns (image record, [(panel record, grayscale)])."""
    path = resolve_inside(root, rel)
    series = series_description(path)
    record = {"source": rel, "series": series}
    try:
        bgr = read_bgr(path)
    except Exception:
        return {**record, "reason": "unreadable"}, []
    found, reason = find_panels(bgr)
    if found is None:
        return {**record, "reason": reason, "width": bgr.shape[1], "height": bgr.shape[0]}, []
    json_eye = series_laterality(series)
    record = {**record, "layout": found.layout, "scans": ",".join(p.scan or "?" for p in found.panels)}
    panels = []
    for panel in found.panels:
        # the image decides the eye (printed letter, or the side of a "Both" page); the JSON only supports
        if panel.eye:
            eye, rule = panel.eye, "both_layout"
        elif found.eye:
            eye, rule = found.eye, "printed_letter"
        else:
            eye, rule = json_eye, ("series" if json_eye else "")
        flags = []
        if rule in ("printed_letter", "both_layout") and json_eye and eye != json_eye:
            flags.append("eye_conflict")
        if eye is None:
            flags.append("eye_unknown")
        if found.layout == "generic":
            flags.append("unknown_layout")
        gray, info = clean_panel(panel_image(bgr, panel), found.layout, panel.scan,
                                  label_px=0 if found.layout == "screen" else int(0.017 * bgr.shape[0]))
        retina = retina_columns(gray)
        if retina < MIN_RETINA_COLUMNS:
            flags.append("no_retina_band")
        x0, y0, x1, y1 = panel.box
        panels.append(({"scan": panel.scan, "eye": eye or "", "eye_rule": rule, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "cut_left": info["cut_left"], "buttons_top_right": info["buttons_top_right"],
                        "retina_columns": round(retina, 3), "flags": flags}, gray))
    return record, panels


def process_folder(job: tuple) -> list[dict]:
    cv2.setNumThreads(1)
    root, out, folder, rels, opts = job
    root, out = Path(root), Path(out)
    rows = []
    for index, rel in enumerate(rels):
        record, panels = process_image(root, rel)
        if not panels:
            rows.append({"kind": "skipped", **record})
            continue
        name = base_name(folder, rel, index, len(rels))
        for number, (panel, gray) in enumerate(panels, 1):
            if opts["size"]:
                gray = to_square(gray, opts["size"])
            # e.g. _bscan_h, _disc_circle; unknown layout: _bscan, numbered if there are several
            part = SCAN_NAMES[panel["scan"]] + (f"_{number}" if not panel["scan"] and len(panels) > 1 else "")
            filename = f"{name}_{panel['eye'].lower() or 'x'}_{part}.{opts['format']}"
            target = REVIEW if panel["flags"] else CLEAN
            ok, buf = cv2.imencode(f".{opts['format']}", gray, [cv2.IMWRITE_JPEG_QUALITY, 95] if opts["format"] == "jpg" else [])
            if ok:
                buf.tofile(str(out / target / filename))
                rows.append({"kind": "crop", "file": f"{target}/{filename}", "folder": target, **record, **panel,
                             "out_width": gray.shape[1], "out_height": gray.shape[0], "flags": ";".join(panel["flags"])})
    return rows


def json_only_folders(root: Path) -> int:
    """Folders that have a sidecar but no image (nothing to crop there)."""
    count = 0
    for d in (p for p in root.rglob("*") if p.is_dir()):
        files = [f for f in d.iterdir() if f.is_file()]
        if any(f.suffix.lower() == ".json" for f in files) and not any(f.suffix.lower() in {".jpg", ".jpeg", ".png"} for f in files):
            count += 1
    return count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crop the horizontal and vertical foveal B-scans out of OCT exports (OCTID style).")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, default=0, help="Pad to a square and resize to SIZE (e.g. 518 for DINOv2). 0 = native panel size.")
    parser.add_argument("--format", choices=("png", "jpg"), default="png")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=0, help="Only the first N folders (trial run).")
    parser.add_argument("--fresh", action="store_true", help="Delete earlier results in --out and start over.")
    args = parser.parse_args(argv)

    if not args.input.is_dir():
        parser.error(f"Input folder not found: {args.input}")
    progress = args.out / INTERNAL / PROGRESS
    if not args.fresh and progress.exists() and _progress_version(progress) != VERSION:
        # results of an older program version (other names, other cleaning): never mix them with new ones
        print(f"{args.out} holds results of an older version of this program - starting over (as with --fresh).")
        args.fresh = True
    prepare(args.out, args.fresh)

    groups = group_by_folder(iter_images(args.input))
    folders = sorted(groups)[: args.limit or None]
    done: dict[str, list[dict]] = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                if entry.get("version") == VERSION:
                    done[entry["folder"]] = entry["rows"]
            except (ValueError, KeyError):
                pass
    todo = [f for f in folders if f not in done]
    workers = max(1, min(args.workers, len(todo)))
    print(f"{len(folders)} folders with images, {len(done)} already done, {len(todo)} to do ({workers} workers)")

    opts = {"size": args.size or None, "format": args.format}
    jobs = [(str(args.input), str(args.out), f, groups[f], opts) for f in todo]
    started = time.time()
    with progress.open("a", encoding="utf-8") as sink:
        pool = ProcessPoolExecutor(workers) if workers > 1 else None
        try:
            results = pool.map(process_folder, jobs, chunksize=4) if pool else map(process_folder, jobs)
            for n, (folder, rows) in enumerate(zip(todo, results), 1):
                done[folder] = rows
                sink.write(json.dumps({"version": VERSION, "folder": folder, "rows": rows}, ensure_ascii=False) + "\n")
                if n % 100 == 0 or n == len(todo):
                    sink.flush()
                    print(f"  {n}/{len(todo)} folders  {time.time() - started:.0f}s", flush=True)
        finally:
            if pool:
                pool.shutdown()

    rows = [row for f in folders for row in done.get(f, [])]
    crops = [r for r in rows if r["kind"] == "crop"]
    skipped = [r for r in rows if r["kind"] == "skipped"]
    for name, data, fields in (
        ("manifest.csv", crops, ["file", "folder", "source", "layout", "scan", "scans", "eye", "eye_rule", "series", "x0", "y0", "x1", "y1",
                                 "cut_left", "buttons_top_right", "retina_columns", "out_width", "out_height", "flags"]),
        ("bukan_target.csv", skipped, ["source", "series", "reason", "width", "height"]),
    ):
        with (args.out / INTERNAL / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)

    summary = {
        "folders_with_images": len(folders),
        "folders_json_only": json_only_folders(args.input),
        "bscans": {CLEAN: sum(r["folder"] == CLEAN for r in crops), REVIEW: sum(r["folder"] == REVIEW for r in crops)},
        "scan": dict(collections.Counter(r["scan"] for r in crops)),
        "layout": dict(collections.Counter(r["layout"] for r in crops)),
        "images_with_macula_h_and_v": len({r["source"] for r in crops if {"h", "v"} <= set(r["scans"].split(","))}),
        "images_disc_map": len({r["source"] for r in crops if r["layout"] == "report_disc"}),
        "eye_rule": dict(collections.Counter(r["eye_rule"] or "unknown" for r in crops)),
        "review_reasons": dict(collections.Counter(f for r in crops for f in r["flags"].split(";") if f)),
        "not_target": dict(collections.Counter(r["reason"] for r in skipped)),
    }
    (args.out / INTERNAL / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done. Clean B-scans: {args.out / CLEAN}   To check: {args.out / REVIEW}")
    print_summary(reconcile(args.input, args.out), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
