"""Synthetic Nidek-like OCT exports (no real patient data): printed reports and viewer screen captures."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

REPORT_W, REPORT_H = 3165, 2072
V_BOX = (1216, 477, 1746, 1539)          # vertical B-scan in the report
SCREEN_V_BOX = (503, 216, 725, 652)      # vertical B-scan in the screen capture
SCREEN_W, SCREEN_H = 1340, 920


def bscan(width: int, height: int, seed: int = 0, myopic: bool = False) -> np.ndarray:
    """Speckled dark background with a curved bright retinal band and a dip (fovea) in the middle.
    myopic: a steep V-shaped retina that reaches the top corners (high myopia)."""
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal(22, 8, (height, width)), 0, 255)
    xs = np.arange(width)
    centre = height * 0.55 + 0.05 * height * np.sin(xs / width * np.pi) - 0.06 * height * np.exp(-((xs - width / 2) / (0.06 * width)) ** 2)
    if myopic:
        centre = height * (0.02 + 0.6 * (1 - np.abs(xs - width / 2) / (width / 2)))
    for x in xs:
        top, thick = int(centre[x]), int(0.12 * height)
        img[top: top + thick, x] = np.clip(rng.normal(150, 25, min(thick, height - top)), 0, 255)
        img[top + thick: top + thick + 4, x] = 230   # RPE
    return np.dstack([img] * 3).astype(np.uint8)


def draw_report(eye_letter: str = "L", macula: bool = True, seed: int = 0) -> np.ndarray:
    page = np.full((REPORT_H, REPORT_W, 3), 255, np.uint8)
    page[0:300] = (230, 230, 230)                                 # header area (would hold patient data)
    cv2.putText(page, "Name DUMMY PATIENT  ID 000000", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    page[225:335] = (200, 40, 0)                                   # blue title bar (BGR)
    cv2.putText(page, eye_letter, (26, 390), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    if macula:
        x0, x1, y0 = int(0.0483 * REPORT_W), int(0.3836 * REPORT_W), int(0.744 * REPORT_H)
        page[int(0.23 * REPORT_H): y0, x0: 1214] = (40, 180, 60)  # colourful thickness map
        page[V_BOX[1]: V_BOX[3], 1214] = (215, 240, 197)          # thin light separator line
        vx0, vy0, vx1, vy1 = V_BOX
        vertical = cv2.rotate(bscan(vy1 - vy0, vx1 - vx0, seed + 1), cv2.ROTATE_90_COUNTERCLOCKWISE)   # vitreous left
        vertical = np.ascontiguousarray(vertical)
        cv2.putText(vertical, "HD", (5, vy1 - vy0 - 300), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 80, 80), 2)
        cv2.fillPoly(vertical, [np.array([[vx1 - vx0 - 50, vy1 - vy0 - 50], [vx1 - vx0 - 5, vy1 - vy0 - 27], [vx1 - vx0 - 50, vy1 - vy0 - 5]])], (200, 0, 220))
        page[vy0:vy1, vx0:vx1] = vertical
        page[vy1: y0, 1214:] = 255                                 # white gap above the horizontal panel
        panel = bscan(x1 - x0, REPORT_H - y0, seed)
        cv2.putText(panel, "HD (5/5)", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 80, 80), 2)
        cv2.putText(panel, "Regular Retinal", (150, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 200, 255), 2)
        cv2.putText(panel, "Intensity +5", (430, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        ph, pw = panel.shape[:2]
        cv2.fillPoly(panel, [np.array([[pw - 50, ph - 50], [pw - 5, ph - 27], [pw - 50, ph - 5]])], (240, 230, 0))   # cyan triangle
        page[y0:, x0:x1] = panel
    else:   # e.g. a disc map: other panels, nothing grey next to the map
        page[int(0.21 * REPORT_H): int(0.58 * REPORT_H), int(0.38 * REPORT_W): int(0.63 * REPORT_W)] = (60, 60, 220)
        page[int(0.83 * REPORT_H): int(0.93 * REPORT_H), int(0.37 * REPORT_W): int(0.63 * REPORT_W)] = bscan(
            int(0.63 * REPORT_W) - int(0.37 * REPORT_W), int(0.93 * REPORT_H) - int(0.83 * REPORT_H), seed)
    return page


def _report_page(eye_text: str) -> np.ndarray:
    page = np.full((REPORT_H, REPORT_W, 3), 255, np.uint8)
    page[0:300] = (230, 230, 230)
    cv2.putText(page, "Name DUMMY PATIENT  ID 000000", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 3)
    page[225:335] = (200, 40, 0)
    cv2.putText(page, eye_text, (26, 390), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return page


def _with_cursor(panel: np.ndarray, vertical_line: bool) -> np.ndarray:
    """Orange crosshair line of the viewer through the panel."""
    panel = np.ascontiguousarray(panel)
    h, w = panel.shape[:2]
    if vertical_line:
        panel[:, w // 2 - 1: w // 2 + 2] = (0, 140, 255)
    else:
        panel[h // 2 - 1: h // 2 + 2, :] = (0, 140, 255)
    return panel


# per eye: (kind, x, y, w, h) of the B-scans on a DISC MAP page, measured on RS-3000 exports
DISC_SINGLE = [("disc_circle", 1181, 1715, 814, 219), ("disc_h", 2244, 1668, 531, 265), ("disc_v", 2786, 1255, 265, 531)]
DISC_BOTH = {"OD": [("disc_circle", 129, 1290, 744, 177), ("disc_h", 199, 1855, 377, 188), ("disc_v", 587, 1561, 188, 377)],
             "OS": [("disc_circle", 2313, 1290, 744, 177), ("disc_h", 2610, 1855, 377, 188), ("disc_v", 2411, 1561, 188, 377)]}


def draw_disc_report(eye_letter: str = "R", both: bool = False, seed: int = 0) -> np.ndarray:
    page = _report_page("Both" if both else eye_letter)
    page[int(0.23 * REPORT_H): int(0.5 * REPORT_H), 1200: 1800] = (60, 60, 220)       # coloured RNFLT map
    blocks = DISC_BOTH["OD"] + DISC_BOTH["OS"] if both else DISC_SINGLE
    for i, (kind, x, y, w, h) in enumerate(blocks):
        if kind == "disc_v":   # shown standing: vitreous on the left
            panel = cv2.rotate(bscan(h, w, seed + i), cv2.ROTATE_90_COUNTERCLOCKWISE)
            panel = _with_cursor(panel, vertical_line=False)
        else:
            panel = _with_cursor(bscan(w, h, seed + i), vertical_line=True)
        page[y: y + h, x: x + w] = panel
    return page


def draw_aca_report(seed: int = 0) -> np.ndarray:
    """ACA LINE: two big anterior-segment scans (no retina-shaped blocks)."""
    page = _report_page("Both")
    for i, x in enumerate((111, 1684)):
        page[1007:2034, x: x + 1370] = bscan(1370, 1027, seed + i)
    return page


def draw_screen(buttons: bool = True, macula: bool = True, seed: int = 0, selected: str = "h", myopic: bool = False) -> np.ndarray:
    """Viewer capture, Macula tab. selected: which panel carries the green selection frame ("h" or "map")."""
    img = np.full((SCREEN_H, SCREEN_W, 3), 15, np.uint8)
    cv2.putText(img, "ID 000000 Name DUMMY", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)
    if not macula:   # anterior segment capture: one big square-ish frame
        cv2.rectangle(img, (10, 150), (960, 890), (0, 200, 0), 2)
        img[152:888, 12:958] = bscan(946, 736, seed)
        return img
    img[216:650, 58:501] = (40, 170, 90)                           # thickness map
    img[216:650, 501:503] = (60, 200, 60)                          # its frame line on the right
    vx0, vy0, vx1, vy1 = SCREEN_V_BOX
    vertical = np.ascontiguousarray(cv2.rotate(bscan(vy1 - vy0, vx1 - vx0, seed + 7, myopic), cv2.ROTATE_90_COUNTERCLOCKWISE))
    vh, vw = vertical.shape[:2]
    cv2.fillPoly(vertical, [np.array([[vw - 22, vh - 22], [vw - 3, vh - 12], [vw - 22, vh - 3]])], (200, 0, 220))   # magenta marker
    img[vy0:vy1, vx0:vx1] = vertical
    if selected == "map":
        cv2.rectangle(img, (57, 215), (502, 650), (60, 200, 60), 2)
    x0, y0, x1, y1 = 60, 655, 500, 875
    panel = bscan(x1 - x0, y1 - y0, seed, myopic)
    cv2.putText(panel, "HD (5/5)", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 80, 80), 1)
    cv2.putText(panel, "Intensity +3", (90, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    if buttons:
        ph, pw = panel.shape[:2]
        for bx in (pw - 170, pw - 112, pw - 56):                   # "Intensity / Full Size" top-right
            panel[2:50, bx: bx + 54] = (25, 25, 25)
            panel[2:50, bx: bx + 2] = (170, 170, 170)
            panel[2:50, bx + 52: bx + 54] = (170, 170, 170)
            cv2.circle(panel, (bx + 27, 30), 9, (0, 140, 255), -1)
        panel[80:180, 0:50] = (35, 35, 35)                         # "Cross / Positive" over the left edge
        panel[80:180, 48:50] = (170, 170, 170)
        panel[80:180, 0:2] = (170, 170, 170)
        cv2.line(panel, (10, 110), (40, 110), (0, 0, 230), 2)
    ph, pw = panel.shape[:2]
    cv2.fillPoly(panel, [np.array([[pw - 22, ph - 22], [pw - 3, ph - 12], [pw - 22, ph - 3]])], (240, 230, 0))
    img[y0:y1, x0:x1] = panel
    if selected == "h":
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 1, y1 + 1), (60, 200, 60), 2)   # thin green frame
    return img


def write_image(path: Path, image: np.ndarray, series: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if series is not None:
        path.with_suffix(".json").write_text(json.dumps({
            "00100010": {"vr": "PN", "Value": [{"Alphabetic": "DUMMY^PATIENT"}]},
            "0008103E": {"vr": "LO", "Value": [series]},
        }), encoding="utf-8")


def draw_other_device(seed: int = 0, arrow: str = "h") -> np.ndarray:
    """White page of an unknown device: no blue title bar, an IR photo and one B-scan block."""
    page = np.full((1240, 1754, 3), 255, np.uint8)
    cv2.putText(page, "Name DUMMY PATIENT", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    page[230:740, 250:760] = np.dstack([np.clip(np.random.default_rng(seed).normal(110, 30, (510, 510)), 0, 255)] * 3).astype(np.uint8)
    if arrow == "h":   # green scan arrow on the IR photo
        cv2.arrowedLine(page, (380, 485), (615, 485), (40, 220, 40), 3, tipLength=0.04)
    elif arrow == "v":
        cv2.arrowedLine(page, (505, 370), (505, 605), (40, 220, 40), 3, tipLength=0.04)
    page[850:1100, 255:756] = bscan(501, 250, seed)
    return page


def write_oct_dataset(root: Path) -> Path:
    write_image(root / "exam_a" / "1.jpg", draw_report("L", seed=1))                  # OS from the printed letter
    write_image(root / "exam_b" / "1.jpg", draw_report("R", seed=2), series="OD")     # OD, letter and JSON agree
    write_image(root / "exam_c" / "1.jpg", draw_aca_report(seed=3))                   # ACA LINE -> not a target
    write_image(root / "exam_d" / "1.jpg", draw_screen(buttons=True, seed=4))         # screen, no JSON -> eye unknown
    write_image(root / "exam_e" / "1.jpg", draw_screen(buttons=False, seed=5), series="OS")
    write_image(root / "exam_f" / "1.jpg", draw_screen(macula=False, seed=6), series="OS")   # anterior segment
    write_image(root / "exam_h" / "1.jpg", draw_other_device(seed=8))
    write_image(root / "exam_k" / "1.jpg", draw_disc_report("R", seed=9))                # DISC MAP, one eye
    write_image(root / "exam_l" / "1.jpg", draw_disc_report(both=True, seed=10), series="OCT PAPIL ODS")   # DISC MAP, both eyes
    (root / "exam_g").mkdir(parents=True)
    (root / "exam_g" / "1.json").write_text("{}", encoding="utf-8")                   # sidecar without image
    return root
