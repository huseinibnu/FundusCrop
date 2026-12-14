import math

import cv2
import numpy as np
import pytest

from funduscrop.crop import crop_field
from funduscrop.dataset import expected_eyes, resolve_inside, series_laterality
from funduscrop.propose import propose_image
from synth import draw_fundus

TRUTH = {
    "study1/square_od.jpg": [(450, 450, 423)],
    "study1/square_os.jpg": [(450, 450, 423)],
    "study2/page_ods.jpg": [(470, 620, 380), (1284, 620, 380)],
    "study2/page_plain_ods.jpg": [(470, 620, 380), (1284, 620, 380)],
    "study3/wide_ods.jpg": [(478, 524, 470), (1458, 524, 470)],
}


@pytest.mark.parametrize("text,eyes,lat", [
    ("OD", 1, "OD"), ("os", 1, "OS"), ("FF ODS", 2, None), ("FOTO FUNDUS ODS", 2, None), ("OS SMALL PUPIL", 1, "OS"),
    ("FF OD", 1, "OD"), ("FF", None, None), ("", None, None), ("OD OS", 2, None), ("PODS", None, None),
])
def test_series_description_parsing(text, eyes, lat):
    assert expected_eyes(text) == eyes
    assert series_laterality(text) == lat


@pytest.mark.parametrize("rel", sorted(TRUTH))
def test_fields_found_where_drawn(dataset, rel):
    row = propose_image(dataset, rel)
    assert row["status"] == "auto_ok", row
    got = [(f["cx"], f["cy"], f["r"]) for f in row["fields"]]
    assert len(got) == len(TRUTH[rel])
    for (cx, cy, r), (tx, ty, tr) in zip(got, TRUTH[rel]):
        assert math.hypot(cx - tx, cy - ty) < 0.03 * tr, (rel, got)
        assert abs(r - tr) < 0.03 * tr, (rel, got)


def test_external_eye_photo_is_flagged(dataset):
    row = propose_image(dataset, "study4/eye_photo.jpg")
    assert row["fields"] == []
    assert row["status"] == "needs_review"
    assert {"no_fundus_field", "possible_non_fundus"} <= set(row["flags"])


def test_laterality_guess_from_optic_disc(dataset):
    assert propose_image(dataset, "study1/square_od.jpg")["fields"][0]["laterality_guess"] == "OD"
    assert propose_image(dataset, "study1/square_os.jpg")["fields"][0]["laterality_guess"] == "OS"
    assert [f["laterality_guess"] for f in propose_image(dataset, "study3/wide_ods.jpg")["fields"]] == ["OD", "OS"]


def test_no_patient_data_in_the_record(dataset):
    assert "DUMMY" not in str(propose_image(dataset, "study1/square_od.jpg"))


def test_crop_is_square_centered_and_black_outside():
    img = np.full((300, 400, 3), 200, np.uint8)
    out = crop_field(img, 380, 150, 100, margin=0.0)       # circle runs off the right edge
    assert out.shape == (200, 200, 3)
    assert out[0, 0].tolist() == [0, 0, 0]                 # corner outside the circle
    assert out[100, 50].tolist() == [200, 200, 200]        # inside the circle and the photo
    assert out[100, 190].tolist() == [0, 0, 0]             # inside the circle but beyond the photo edge
    assert crop_field(img, 200, 150, 100, size=64).shape == (64, 64, 3)


def test_resolve_inside_blocks_escape(tmp_path):
    with pytest.raises(ValueError):
        resolve_inside(tmp_path, "../secret.jpg")


def _write(root, rel, img, series):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", img)[1].tofile(str(path))
    path.with_suffix(".json").write_text('{"0008103E": {"Value": ["%s"]}}' % series)


def test_dim_photo_found_by_brightness_fallback_and_flagged_dark(tmp_path):
    img = np.zeros((800, 800, 3), np.uint8)
    draw_fundus(img, 400, 400, 370, dim=0.12)                # too dark for the absolute reddish threshold
    _write(tmp_path, "s/dim.jpg", img, "OD")
    row = propose_image(tmp_path, "s/dim.jpg")
    assert len(row["fields"]) == 1 and abs(row["fields"][0]["r"] - 370) < 12
    assert row["flags"] == ["dark_image"] and row["status"] == "needs_review"


def test_round_but_not_red_is_rejected(tmp_path):
    img = np.zeros((800, 800, 3), np.uint8)
    cv2.circle(img, (400, 400), 300, (70, 90, 80), -1)       # iris-like grey-green disk
    _write(tmp_path, "s/grey.jpg", img, "OD")
    assert propose_image(tmp_path, "s/grey.jpg")["fields"] == []
