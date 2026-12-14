import csv
import json
import shutil

from funduscrop import autocrop, oct as octcrop
from funduscrop.reconcile import main, reconcile
from synth import write_dataset
from synth_oct import write_oct_dataset


def rows_by_source(out):
    return {r["source"]: r for r in json.loads((out / "_program" / "rekonsiliasi.json").read_text(encoding="utf-8"))["files"]}



def test_oct_run_is_reconciled_and_follows_review(tmp_path):
    root = write_oct_dataset(tmp_path / "in")
    (root / "exam_i").mkdir()
    (root / "exam_i" / "scan.dcm").write_bytes(b"DICM")              # a format the program does not read
    out = tmp_path / "out"
    assert octcrop.main(["--input", str(root), "--out", str(out), "--workers", "1"]) == 0

    summary = json.loads((out / "_program" / "rekonsiliasi.json").read_text())   # written automatically at the end
    assert summary["images_in_input"] == 9
    assert summary["status"] == {"tercrop": 5, "perlu_dicek": 2, "tidak_tercrop": 2, "dibuang_saat_review": 0, "belum_diproses": 0}
    assert summary["folders_json_only"] == 1 and summary["files_in_unread_format"] == {".dcm": 1}
    rows = rows_by_source(out)
    assert rows["exam_c/1.jpg"]["status"] == "tidak_tercrop" and rows["exam_c/1.jpg"]["reason"] == "report_no_retina_bscan"
    assert rows["exam_a/1.jpg"]["files"] == "exam_a_os_bscan_h.png;exam_a_os_bscan_v.png" and rows["exam_a/1.jpg"]["json"] == "tidak"
    assert rows["exam_g/"]["status"] == "tanpa_gambar"

    # review: rename the eye-unknown crops and move them to crops/, delete the unknown-layout one
    for name in ("exam_d_x_bscan_h.png", "exam_d_x_bscan_v.png"):
        shutil.move(out / "perlu_dicek" / name, out / "crop" / name.replace("_x_", "_od_"))
    (out / "perlu_dicek" / "exam_h_x_bscan_h.png").unlink()
    assert main(["--input", str(root), "--out", str(out)]) == 0
    rows = rows_by_source(out)
    assert rows["exam_d/1.jpg"]["status"] == "tercrop" and rows["exam_d/1.jpg"]["files"] == "exam_d_od_bscan_h.png;exam_d_od_bscan_v.png"
    assert rows["exam_h/1.jpg"]["status"] == "dibuang_saat_review"
    summary = json.loads((out / "_program" / "rekonsiliasi.json").read_text())
    assert summary["status"]["tercrop"] == 6 and summary["crop_files"]["deleted"] == 1
    assert summary["unexpected_files_in_output"] == {"crop": 0, "perlu_dicek": 0}


def test_autocrop_limit_leaves_images_unprocessed(tmp_path):
    root = write_dataset(tmp_path / "in")
    out = tmp_path / "out"
    assert autocrop.main(["--input", str(root), "--out", str(out), "--workers", "1", "--limit", "1"]) == 0
    summary = reconcile(root, out)
    assert summary["status"]["belum_diproses"] > 0
    assert summary["status"]["tercrop"] + summary["status"]["belum_diproses"] + summary["status"]["tidak_tercrop"] == summary["images_in_input"]
    assert "DUMMY" not in (out / "rekonsiliasi.html").read_text(encoding="utf-8")


def test_report_lists_only_files_not_pulled_with_reason(tmp_path, capsys):
    root = write_oct_dataset(tmp_path / "in")
    (root / "exam_i").mkdir()
    (root / "exam_i" / "scan.dcm").write_bytes(b"DICM")
    out = tmp_path / "out"
    assert octcrop.main(["--input", str(root), "--out", str(out), "--workers", "1"]) == 0
    page = (out / "rekonsiliasi.html").read_text(encoding="utf-8")
    # not pulled: ACA page, cornea capture, a .dcm file, a folder with only JSON - each with its reason
    for name in ("exam_c", "exam_f", "scan.dcm", "exam_g"):
        assert name in page
    assert "segmen anterior" in page and "bukan tab Macula" in page and "hanya berisi JSON" in page
    assert sorted(p.name for p in out.iterdir()) == ["_program", "crop", "perlu_dicek", "rekonsiliasi.html"]   # nothing else
    # only "tidak tercrop" carries reason headings; the other sections are plain lists
    assert page.count("<h3>") == 2 and "OD/OS tidak bisa ditentukan" not in page
    assert "Tidak tercrop" in page and "Perlu dicek" in page                # the full report stays as it was
    assert (root / "exam_c" / "1.jpg").resolve().as_uri() in page          # click opens the original
    assert "DUMMY" not in page
    console = capsys.readouterr().out
    assert "4 file tidak ditarik" in console and "exam_c/1.jpg  ->  Laporan Nidek tanpa B-scan retina" in console


def test_every_reason_code_has_an_explanation():
    """A new flag or reason in the code must get a plain-language line in report.REASONS."""
    import re
    from pathlib import Path
    from funduscrop.report import REASONS
    src = Path(__file__).resolve().parents[1] / "funduscrop"
    codes = set()
    for name in ("autocrop.py", "oct.py", "propose.py"):
        text = (src / name).read_text(encoding="utf-8")
        for pattern in (r'append\("([a-z_0-9]+)"', r'else "([a-z_0-9]+)"\)', r'return None, "([a-z_0-9]+)"',
                        r'\["([a-z_0-9]+)"\] if', r'flags=\["([a-z_0-9]+)"\]', r'"(?:flags|reason)": "([a-z_0-9]+)"'):
            codes.update(re.findall(pattern, text))
    missing = codes - set(REASONS)
    assert len(codes) > 15 and not missing, missing
