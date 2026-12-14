import csv
import json

import cv2
import numpy as np

from funduscrop.oct import clean_panel, find_panels, main, panel_image, report_eye, retina_columns, title_bar, to_square
from synth_oct import (DISC_BOTH, DISC_SINGLE, REPORT_H, REPORT_W, SCREEN_V_BOX, V_BOX, draw_aca_report, draw_disc_report,
                       draw_other_device, draw_report, draw_screen, write_image, write_oct_dataset)


def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def close(box, expected, tol):
    return all(abs(a - b) <= tol for a, b in zip(box, expected))


def test_report_panels_and_printed_eye_letter():
    for letter, eye in (("L", "OS"), ("R", "OD")):
        found, reason = find_panels(draw_report(letter))
        assert reason == "" and found.layout == "report" and found.eye == eye
        assert [p.scan for p in found.panels] == ["h", "v"]
        x0, y0, x1, y1 = found.panels[0].box
        assert abs(x0 - int(0.0483 * REPORT_W)) <= 3 and abs(x1 - int(0.3836 * REPORT_W)) <= 3
        assert abs(y0 - int(0.744 * REPORT_H)) <= 4 and y1 >= REPORT_H - 2
        assert close(found.panels[1].box, V_BOX, 3)            # starts right after the separator line


def test_eye_letter_unclear_gives_none():
    page = draw_report("L")
    cv2.putText(page, "Both", (26, 390), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    hsv = cv2.cvtColor(page, cv2.COLOR_BGR2HSV)
    assert report_eye(cv2.cvtColor(page, cv2.COLOR_BGR2GRAY), title_bar(hsv)[1]) is None


def test_non_retina_layouts_are_not_targets():
    assert find_panels(draw_aca_report()) == (None, "report_no_retina_bscan")
    assert find_panels(draw_screen(macula=False)) == (None, "screen_not_macula_bscan")


def test_disc_map_one_eye():
    found, reason = find_panels(draw_disc_report("R"))
    assert reason == "" and found.layout == "report_disc" and found.eye == "OD"
    got = {p.scan: p.box for p in found.panels}
    for kind, x, y, w, h in DISC_SINGLE:
        assert close(got[kind], (x, y, x + w, y + h), 3) and all(p.eye is None for p in found.panels)


def test_disc_map_both_eyes_split_left_right():
    found, reason = find_panels(draw_disc_report(both=True))
    assert reason == "" and found.eye is None and len(found.panels) == 6
    for eye, blocks in DISC_BOTH.items():
        got = {p.scan: p.box for p in found.panels if p.eye == eye}
        for kind, x, y, w, h in blocks:
            assert close(got[kind], (x, y, x + w, y + h), 3)


def test_disc_vertical_scan_turned_and_cursor_removed():
    page = draw_disc_report("R")
    found, _ = find_panels(page)
    for panel in found.panels:
        gray, _ = clean_panel(panel_image(page, panel), "report_disc", panel.scan, label_px=35)
        assert gray.shape[1] > gray.shape[0] and retina_columns(gray) > 0.9   # retina runs left-right
        hsv = cv2.cvtColor(panel_image(page, panel), cv2.COLOR_BGR2HSV)
        line = hsv[..., 1] > 60
        assert gray[line].mean() < 200                                         # orange line no longer bright


def test_vertical_scan_is_turned_vitreous_up():
    page = draw_report("L")
    found, _ = find_panels(page)
    vertical = found.panels[1]
    gray, _ = clean_panel(panel_image(page, vertical), "report", "v")
    h, w = gray.shape
    assert w > h                                               # now wide, like the horizontal scan
    assert gray[: h // 4].mean() < 40 and retina_columns(gray) > 0.9
    assert gray[-60:, :60].mean() < 60                         # magenta triangle (now bottom-left) inpainted


def test_screen_panels_and_buttons():
    screen = draw_screen(buttons=True)
    found, reason = find_panels(screen)
    assert reason == "" and found.layout == "screen" and [p.scan for p in found.panels] == ["h", "v"]
    x0, y0, x1, y1 = found.panels[0].box
    assert 60 <= x0 <= 64 and 655 <= y0 <= 659 and 496 <= x1 <= 500 and 871 <= y1 <= 875
    assert close(found.panels[1].box, SCREEN_V_BOX, 2)
    gray, info = clean_panel(panel_image(screen, found.panels[0]), "screen", "h")
    assert info["buttons_top_right"] and 45 <= info["cut_left"] <= 56
    assert gray[: int(0.2 * gray.shape[0])].max() < 120        # no bright button borders left


def test_screen_with_map_selected_and_steep_myopic_retina():
    """The green frame sits on the thickness map, not on the B-scan; the retina is a steep V that reaches
    the top corners. Both panels are found from their marker triangles and nothing is cut or filled."""
    screen = draw_screen(buttons=False, selected="map", myopic=True)
    found, reason = find_panels(screen)
    assert reason == "" and [p.scan for p in found.panels] == ["h", "v"]
    assert close(found.panels[0].box, (60, 655, 500, 875), 2) and close(found.panels[1].box, SCREEN_V_BOX, 2)
    gray, info = clean_panel(panel_image(screen, found.panels[0]), "screen", "h")
    assert info["cut_left"] == 0 and not info["buttons_top_right"]          # steep retina is not a button
    assert gray[5:30, :40].mean() > 80                                      # the retina in the top-left corner is kept


def test_clean_panel_keeps_the_whole_panel():
    page = draw_report("L")
    found, _ = find_panels(page)
    panel = panel_image(page, found.panels[0])
    gray, info = clean_panel(panel, "report", "h")
    assert gray.shape == panel.shape[:2] and info["cut_left"] == 0   # nothing cut off
    assert gray[:40, : int(0.6 * gray.shape[1])].max() < 120         # label inpainted
    assert gray[-50:, -50:].mean() < 60                              # triangle inpainted


def test_unknown_layout_bscan_found():
    found, reason = find_panels(draw_other_device())
    assert reason == "" and found.layout == "generic" and len(found.panels) == 1
    assert close(found.panels[0].box, (255, 850, 756, 1100), 4)        # the IR photo (square) is not taken
    assert found.panels[0].scan == "h"                                  # from the green arrow on the IR photo
    assert find_panels(draw_other_device(arrow="v"))[0].panels[0].scan == "v"
    assert find_panels(draw_other_device(arrow=""))[0].panels[0].scan == ""


def test_to_square_pads_and_resizes():
    out = to_square(np.full((100, 200), 255, np.uint8), 64)
    assert out.shape == (64, 64) and out[0, 32] == 0 and out[32, 32] == 255


def test_batch_run(tmp_path):
    root = write_oct_dataset(tmp_path / "in")
    out = tmp_path / "out"
    assert main(["--input", str(root), "--out", str(out), "--workers", "1"]) == 0
    assert sorted(p.name for p in (out / "crop").iterdir()) == [
        "exam_a_os_bscan_h.png", "exam_a_os_bscan_v.png", "exam_b_od_bscan_h.png", "exam_b_od_bscan_v.png",
        "exam_e_os_bscan_h.png", "exam_e_os_bscan_v.png",
        "exam_k_od_disc_bscan_h.png", "exam_k_od_disc_bscan_v.png", "exam_k_od_disc_circle.png",
        "exam_l_od_disc_bscan_h.png", "exam_l_od_disc_bscan_v.png", "exam_l_od_disc_circle.png",
        "exam_l_os_disc_bscan_h.png", "exam_l_os_disc_bscan_v.png", "exam_l_os_disc_circle.png"]
    assert sorted(p.name for p in (out / "perlu_dicek").iterdir()) == [
        "exam_d_x_bscan_h.png", "exam_d_x_bscan_v.png", "exam_h_x_bscan_h.png"]
    rows = {r["file"]: r for r in read_csv(out / "_program" / "manifest.csv")}
    assert rows["crop/exam_a_os_bscan_v.png"]["eye_rule"] == "printed_letter"
    assert rows["crop/exam_e_os_bscan_h.png"]["eye_rule"] == "series"
    assert rows["perlu_dicek/exam_d_x_bscan_h.png"]["flags"] == "eye_unknown"
    assert rows["perlu_dicek/exam_h_x_bscan_h.png"]["flags"] == "eye_unknown;unknown_layout"
    skipped = {r["source"]: r["reason"] for r in read_csv(out / "_program" / "bukan_target.csv")}
    assert skipped == {"exam_c/1.jpg": "report_no_retina_bscan", "exam_f/1.jpg": "screen_not_macula_bscan"}
    assert rows["crop/exam_l_os_disc_circle.png"]["eye_rule"] == "both_layout"
    crop = cv2.imread(str(out / "crop" / "exam_a_os_bscan_v.png"), cv2.IMREAD_UNCHANGED)
    assert crop.ndim == 2 and crop.shape[1] > crop.shape[0] > 500
    summary = json.loads((out / "_program" / "summary.json").read_text())
    assert summary["folders_json_only"] == 1 and summary["bscans"] == {"crop": 15, "perlu_dicek": 3}
    assert summary["images_with_macula_h_and_v"] == 4 and summary["images_disc_map"] == 2
    for name in ("manifest.csv", "bukan_target.csv", "summary.json"):
        assert "DUMMY" not in (out / "_program" / name).read_text(encoding="utf-8")


def test_eye_conflict_goes_to_review(tmp_path):
    write_image(tmp_path / "in" / "exam" / "1.jpg", draw_report("L"), series="OD")
    out = tmp_path / "out"
    assert main(["--input", str(tmp_path / "in"), "--out", str(out), "--workers", "1", "--size", "256"]) == 0
    files = sorted((out / "perlu_dicek").iterdir())
    assert [p.name for p in files] == ["exam_os_bscan_h.png", "exam_os_bscan_v.png"]
    assert cv2.imread(str(files[0]), cv2.IMREAD_UNCHANGED).shape == (256, 256)
    assert {r["flags"] for r in read_csv(out / "_program" / "manifest.csv")} == {"eye_conflict"}


def test_results_of_an_older_version_are_redone(tmp_path):
    write_image(tmp_path / "in" / "exam" / "1.jpg", draw_report("L"))
    out = tmp_path / "out"
    (out / "crop").mkdir(parents=True)
    (out / "crop" / "exam_os_bscan.png").write_bytes(b"old")            # name used by version 1
    (out / "_program").mkdir(parents=True)
    (out / "_program" / "progress.jsonl").write_text(json.dumps({"folder": "exam", "rows": []}) + "\n", encoding="utf-8")
    assert main(["--input", str(tmp_path / "in"), "--out", str(out), "--workers", "1"]) == 0
    assert sorted(p.name for p in (out / "crop").iterdir()) == ["exam_os_bscan_h.png", "exam_os_bscan_v.png"]
    assert main(["--input", str(tmp_path / "in"), "--out", str(out), "--workers", "1"]) == 0   # same version: resumes
    assert json.loads((out / "_program" / "summary.json").read_text())["bscans"]["crop"] == 2
