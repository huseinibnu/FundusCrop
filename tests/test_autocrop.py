import csv
import json

import cv2
import numpy as np

from funduscrop.autocrop import main
from synth import draw_fundus, write_dataset


def read_csv(path):
    return list(csv.DictReader(path.open(encoding="utf-8")))


def test_autocrop_names_by_folder_and_eye(tmp_path):
    root = write_dataset(tmp_path / "in")
    out = tmp_path / "out"
    assert main(["--input", str(root), "--out", str(out), "--workers", "1", "--size", "256"]) == 0
    clean = sorted(p.name for p in (out / "crop").iterdir())
    assert clean == [
        "study1_1_od.png", "study1_2_os.png",                       # two single-eye photos in one folder: numbered, eye from metadata
        "study2_1_od.png", "study2_1_os.png", "study2_2_od.png", "study2_2_os.png",   # report pages: left = OD, right = OS
        "study3_od.png", "study3_os.png",                           # wide frame with two touching fields
    ]
    assert list((out / "perlu_dicek").iterdir()) == []
    skipped = read_csv(out / "_program" / "tidak_terpotong.csv")
    assert [r["source"] for r in skipped] == ["study4/eye_photo.jpg"] and "no_fundus_field" in skipped[0]["flags"]
    rows = {r["file"]: r for r in read_csv(out / "_program" / "manifest.csv")}
    assert rows["crop/study3_od.png"]["eye_rule"] == "layout" and rows["crop/study1_1_od.png"]["eye_rule"] == "series"
    # the synthetic pages put the optic disc where a real OD/OS would have it, so both rules agree
    assert all(r["disc_agrees"] == "true" for r in rows.values() if r["eye_rule"] == "layout")
    crop = cv2.imread(str(out / "crop" / "study3_od.png"))
    assert crop.shape == (256, 256, 3) and crop[0, 0].tolist() == [0, 0, 0]
    summary = json.loads((out / "_program" / "summary.json").read_text())
    assert summary["images_cropped_clean"] == 5 and summary["images_not_cropped"] == 1 and summary["crops"]["crop"] == 8
    assert "DUMMY" not in (out / "_program" / "manifest.csv").read_text(encoding="utf-8")


def test_autocrop_resumes_and_routes_uncertain_images(tmp_path, capsys):
    root = write_dataset(tmp_path / "in")
    # a page whose metadata says OD although it shows two photos -> perlu_dicek, still named od/os by layout
    img = np.full((1240, 1754, 3), 255, np.uint8)
    draw_fundus(img, 470, 620, 380, disc="right")
    draw_fundus(img, 1284, 620, 380, disc="left")
    (root / "study5").mkdir()
    cv2.imencode(".jpg", img)[1].tofile(str(root / "study5" / "x.jpg"))
    (root / "study5" / "x.json").write_text('{"0008103E": {"Value": ["OD"]}}')
    out = tmp_path / "out"
    main(["--input", str(root), "--out", str(out), "--workers", "1", "--limit", "2"])
    assert "2 folders, 0 already done" in capsys.readouterr().out
    main(["--input", str(root), "--out", str(out), "--workers", "1"])
    assert "5 folders, 2 already done, 3 to do" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "perlu_dicek").iterdir()) == ["study5_od.png", "study5_os.png"]
    reasons = json.loads((out / "_program" / "summary.json").read_text())["review_reasons"]
    assert reasons == {"count_mismatch": 2}
    # opt-in: accept a pure eye-count mismatch as clean
    main(["--input", str(root), "--out", str(out), "--workers", "1", "--fresh", "--accept-count-mismatch"])
    assert (out / "crop" / "study5_os.png").exists() and not any((out / "perlu_dicek").iterdir())
