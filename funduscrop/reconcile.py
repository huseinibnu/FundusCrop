"""Reconciliation: every file in the input folder against what the crop run made of it.

    python -m funduscrop.reconcile --input <data folder> --out <output folder of that run>

Runs automatically at the end of autocrop and oct; run it by hand after reviewing (moving files from
perlu_dicek/ to crop/, deleting bad ones) to see the current state. It looks at the files on disk, so
moves and deletions made during review are counted.

Writes inside --out:
    rekonsiliasi.html           the report for people (see report.py)
    _program/rekonsiliasi.json  the counts, plus one entry per file with its status and crops (for programs)

Status per image
    tercrop             all its crops are in crop/
    perlu_dicek         at least one crop is still in perlu_dicek/
    tidak_tercrop       processed, but nothing could be cropped (reason column says why)
    dibuang_saat_review the crops were made but have been deleted since (judged wrong in review)
    belum_diproses      not in the run's results yet (run stopped early, or --limit)
Other rows
    tanpa_gambar        a folder with only a JSON sidecar
    format_tidak_dibaca a file that is neither an image the programs read nor a JSON sidecar

Only file names and statuses are written - no image content, no patient data.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

from .dataset import IMAGE_SUFFIXES, iter_images
from .report import not_pulled, write_html

from .outputs import CLEAN, INTERNAL, REPORT, REVIEW  # noqa: E402
SKIPPED_FILES = ("tidak_terpotong.csv", "bukan_target.csv")   # autocrop / oct
IGNORED_SUFFIXES = {".json"}


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _locate(name: str, on_disk: dict[str, set[str]]) -> tuple[str | None, str | None]:
    """Where a crop file is now: (folder, current name). A file named ..._x_... (eye unknown) may have been
    renamed to _od_/_os_ during review; that still counts as the same file."""
    candidates = [name] + ([name.replace("_x_", "_od_", 1), name.replace("_x_", "_os_", 1)] if "_x_" in name else [])
    for sub in (CLEAN, REVIEW):
        for candidate in candidates:
            if candidate in on_disk[sub]:
                return sub, candidate
    return None, None


def reconcile(input_dir: Path, out: Path) -> dict:
    input_dir, out = Path(input_dir), Path(out)
    images = iter_images(input_dir)
    made: dict[str, list[str]] = collections.defaultdict(list)       # source -> crop file names
    flags: dict[str, set[str]] = collections.defaultdict(set)
    for row in _read_csv(out / INTERNAL / "manifest.csv"):
        made[row["source"]].append(row["file"].rsplit("/", 1)[-1])
        flags[row["source"]].update(f for f in row.get("flags", "").split(";") if f)
    skipped: dict[str, str] = {}
    for name in SKIPPED_FILES:
        for row in _read_csv(out / INTERNAL / name):
            skipped[row["source"]] = row.get("reason") or row.get("flags") or ""
    on_disk = {sub: {p.name for p in (out / sub).iterdir()} if (out / sub).is_dir() else set() for sub in (CLEAN, REVIEW)}

    rows = []
    for rel in images:
        folder = rel.rsplit("/", 1)[0] if "/" in rel else ""
        has_json = (input_dir / rel).with_suffix(".json").exists()
        files = made.get(rel, [])
        found = {f: _locate(f, on_disk) for f in files}
        in_clean = [f for f, (sub, _) in found.items() if sub == CLEAN]
        in_review = [f for f, (sub, _) in found.items() if sub == REVIEW]
        files = [name or f for f, (_, name) in found.items()]     # current names (after a rename in review)
        deleted = len(files) - len(in_clean) - len(in_review)
        if files:
            status = "perlu_dicek" if in_review else ("tercrop" if in_clean else "dibuang_saat_review")
            reason = ";".join(sorted(flags[rel])) if in_review else ""
        elif rel in skipped:
            status, reason = "tidak_tercrop", skipped[rel]
        else:
            status, reason = "belum_diproses", ""
        rows.append({"source": rel, "folder": folder, "json": "ada" if has_json else "tidak", "status": status,
                     "crops_made": len(files), "in_crops": len(in_clean), "in_perlu_dicek": len(in_review),
                     "deleted": deleted, "files": ";".join(files), "reason": reason})

    # folders that only hold a sidecar, and files in a format nobody reads
    image_folders = {r["folder"] for r in rows}
    for d in sorted(p for p in input_dir.rglob("*") if p.is_dir()):
        rel_dir = d.relative_to(input_dir).as_posix()
        files = [p for p in d.iterdir() if p.is_file()]
        if rel_dir not in image_folders and any(p.suffix.lower() == ".json" for p in files):
            rows.append({"source": rel_dir + "/", "folder": rel_dir, "json": "ada", "status": "tanpa_gambar", "crops_made": 0,
                         "in_crops": 0, "in_perlu_dicek": 0, "deleted": 0, "files": "", "reason": "folder hanya berisi JSON"})
    for p in sorted(input_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() not in IMAGE_SUFFIXES | IGNORED_SUFFIXES:
            rel = p.relative_to(input_dir).as_posix()
            rows.append({"source": rel, "folder": rel.rsplit("/", 1)[0] if "/" in rel else "", "json": "", "status": "format_tidak_dibaca",
                         "crops_made": 0, "in_crops": 0, "in_perlu_dicek": 0, "deleted": 0, "files": "", "reason": p.suffix.lower() or "tanpa ekstensi"})


    image_rows = [r for r in rows if r["status"] not in ("tanpa_gambar", "format_tidak_dibaca")]
    status = collections.Counter(r["status"] for r in image_rows)
    summary = {
        "images_in_input": len(images),
        "images_with_json": sum(r["json"] == "ada" for r in image_rows),
        "images_without_json": sum(r["json"] == "tidak" for r in image_rows),
        "status": {k: status.get(k, 0) for k in ("tercrop", "perlu_dicek", "tidak_tercrop", "dibuang_saat_review", "belum_diproses")},
        "crop_files": {"in_crops": sum(r["in_crops"] for r in image_rows), "in_perlu_dicek": sum(r["in_perlu_dicek"] for r in image_rows),
                       "deleted": sum(r["deleted"] for r in image_rows)},
        "unexpected_files_in_output": {sub: len(on_disk[sub] - {f for r in image_rows for f in r["files"].split(";") if f}) for sub in (CLEAN, REVIEW)},
        "not_cropped_reasons": dict(collections.Counter(r["reason"] for r in image_rows if r["status"] == "tidak_tercrop")),
        "folders_json_only": sum(r["status"] == "tanpa_gambar" for r in rows),
        "files_in_unread_format": dict(collections.Counter(r["reason"] for r in rows if r["status"] == "format_tidak_dibaca")),
    }
    (out / INTERNAL / "rekonsiliasi.json").write_text(json.dumps({**summary, "files": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    write_html(rows, summary, input_dir, out)
    summary["not_pulled"] = not_pulled(rows)
    summary["files"] = rows
    return summary


def print_summary(summary: dict, out: Path) -> None:
    items = summary["not_pulled"]
    print(f"\nRekonsiliasi: {summary['images_in_input']} gambar di folder sumber, {len(items)} file tidak ditarik.")
    for source, reason in items[:50]:
        print(f"  {source}  ->  {reason}")
    if len(items) > 50:
        print(f"  ... dan {len(items) - 50} lagi")
    print(f"  Laporan (buka di browser): {(Path(out) / REPORT).resolve()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare every image in the input folder with the crops made of it.")
    parser.add_argument("--input", required=True, type=Path, help="The data folder the crop run read.")
    parser.add_argument("--out", required=True, type=Path, help="The output folder of that crop run, e.g. output/semua/cfp.")
    args = parser.parse_args(argv)
    if not args.input.is_dir():
        parser.error(f"Input folder not found: {args.input}")
    if not (args.out / INTERNAL / "manifest.csv").exists():
        parser.error(f"No manifest.csv in {args.out} - run autocrop or oct first.")
    print_summary(reconcile(args.input, args.out), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
