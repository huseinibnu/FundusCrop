"""Automatic batch crop: every image in every folder -> square crops named after the folder, no review UI.

    python -m funduscrop.autocrop --input <folder> --out output/semua/cfp [--size 518]

Output (inside --out), see outputs.py:
    crop/               clean results: <folder>_od.png, <folder>_os.png
    perlu_dicek/        same naming; look through them and move the good ones into crop/
    rekonsiliasi.html   source images that were not pulled out, and why
    _program/           manifest.csv, tidak_terpotong.csv, summary.json, progress.jsonl (leave alone)

Eye naming
    2 fields in one image -> left = OD, right = OS (layout of the camera's ODS print-outs)
    1 field               -> OD/OS from the series description (OD/OS); else the optic-disc guess
    anything else         -> perlu_dicek with _1, _2 ... instead of _od/_os

Interrupted runs resume: folders already done are skipped (use --fresh to start over).
Only file names, the series description and circle geometry are written - no patient data.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from .crop import crop_field
from .reconcile import print_summary, reconcile
from .dataset import iter_images, resolve_inside
from .detect import read_bgr
from .propose import propose_image

from .outputs import CLEAN, INTERNAL, PROGRESS, REVIEW, prepare  # noqa: E402


def group_by_folder(images: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for rel in images:
        folder = rel.rsplit("/", 1)[0] if "/" in rel else ""
        groups[folder].append(rel)
    return dict(groups)


def base_name(folder: str, rel: str, index: int, count: int) -> str:
    """<folder> (or the file stem for images at the top level), plus a number when a folder has several images."""
    name = folder.rsplit("/", 1)[-1] if folder else rel.rsplit(".", 1)[0]
    return f"{name}_{index + 1}" if count > 1 else name


def eye_labels(record: dict) -> tuple[list[str], str] | None:
    """Suffix per field (fields are sorted left to right) and the rule used; None when not decidable."""
    fields = record["fields"]
    if len(fields) == 2:
        return ["od", "os"], "layout"
    if len(fields) == 1:
        if record.get("series_laterality"):
            return [record["series_laterality"].lower()], "series"
        if fields[0].get("laterality_guess"):
            return [fields[0]["laterality_guess"].lower()], "disc_guess"
    return None


def process_folder(job: tuple) -> list[dict]:
    """Detect, crop and write every image of one folder. Runs in a worker process."""
    cv2.setNumThreads(1)
    root, out, folder, rels, opts = job
    root, out = Path(root), Path(out)
    rows = []
    for index, rel in enumerate(rels):
        record = propose_image(root, rel)
        name = base_name(folder, rel, index, len(rels))
        flags = list(record["flags"])
        labels = eye_labels(record)
        if record["fields"] and labels is None:
            flags.append("eye_unknown" if len(record["fields"]) == 1 else "more_than_two_fields")
        if not record["fields"]:
            rows.append({"kind": "skipped", "source": rel, "series": record.get("series", ""), "flags": ";".join(flags)})
            continue
        target = REVIEW if flags and not (opts["accept_count_mismatch"] and set(flags) == {"count_mismatch"}) else CLEAN
        suffixes = labels[0] if labels else [str(i + 1) for i in range(len(record["fields"]))]
        rule = labels[1] if labels else "number"
        try:
            image = read_bgr(resolve_inside(root, rel))
        except Exception:
            rows.append({"kind": "skipped", "source": rel, "series": record.get("series", ""), "flags": "unreadable"})
            continue
        for field, suffix in zip(record["fields"], suffixes):
            crop = crop_field(image, field["cx"], field["cy"], field["r"], margin=opts["margin"], size=opts["size"], mask_outside=opts["mask"])
            filename = f"{name}_{suffix}.{opts['format']}"
            ok, buf = cv2.imencode(f".{opts['format']}", crop, [cv2.IMWRITE_JPEG_QUALITY, 95] if opts["format"] == "jpg" else [])
            if not ok:
                continue
            buf.tofile(str(out / target / filename))
            disc = field.get("laterality_guess") or ""
            rows.append({"kind": "crop", "file": f"{target}/{filename}", "folder": target, "source": rel, "eye": suffix.upper() if rule != "number" else "",
                         "eye_rule": rule, "disc_guess": disc,
                         "disc_agrees": "" if rule == "number" or not disc else str(disc.lower() == suffix).lower(),
                         "series": record.get("series", ""), "fields_in_image": len(record["fields"]),
                         "cx": field["cx"], "cy": field["cy"], "r": field["r"], "method": field.get("method", "classic"),
                         "crop_size": crop.shape[0], "flags": ";".join(flags)})
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crop every fundus photo automatically, named <folder>_od / <folder>_os.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--size", type=int, default=0, help="Resize crops to SIZE x SIZE (e.g. 518 for DINOv2). 0 = keep native size.")
    parser.add_argument("--margin", type=float, default=0.02, help="Extra border around the circle (fraction of the radius).")
    parser.add_argument("--no-mask", action="store_true", help="Keep pixels outside the circle (default: black, removes printed text).")
    parser.add_argument("--format", choices=("png", "jpg"), default="png")
    parser.add_argument("--accept-count-mismatch", action="store_true",
                        help="Put images whose eye count differs from OD/OS/ODS in the metadata into crop/ anyway (when nothing else is wrong).")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=0, help="Only the first N folders (trial run).")
    parser.add_argument("--fresh", action="store_true", help="Delete earlier results in --out and start over.")
    args = parser.parse_args(argv)

    if not args.input.is_dir():
        parser.error(f"Input folder not found: {args.input}")
    prepare(args.out, args.fresh)

    groups = group_by_folder(iter_images(args.input))
    folders = sorted(groups)[: args.limit or None]
    progress = args.out / INTERNAL / PROGRESS
    done: dict[str, list[dict]] = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
                done[entry["folder"]] = entry["rows"]
            except (ValueError, KeyError):
                pass   # half-written last line of an interrupted run
    todo = [f for f in folders if f not in done]
    print(f"{len(folders)} folders, {len(done)} already done, {len(todo)} to do ({args.workers} workers)")

    opts = {"size": args.size or None, "margin": args.margin, "mask": not args.no_mask, "format": args.format,
            "accept_count_mismatch": args.accept_count_mismatch}
    jobs = [(str(args.input), str(args.out), f, groups[f], opts) for f in todo]
    started = time.time()
    with progress.open("a", encoding="utf-8") as sink:
        pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
        try:
            results = pool.map(process_folder, jobs, chunksize=4) if pool else map(process_folder, jobs)
            for n, (folder, rows) in enumerate(zip(todo, results), 1):
                done[folder] = rows
                sink.write(json.dumps({"folder": folder, "rows": rows}, ensure_ascii=False) + "\n")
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
        ("manifest.csv", crops, ["file", "folder", "source", "eye", "eye_rule", "disc_guess", "disc_agrees", "series", "fields_in_image",
                                 "cx", "cy", "r", "method", "crop_size", "flags"]),
        ("tidak_terpotong.csv", skipped, ["source", "series", "flags"]),
    ):
        with (args.out / INTERNAL / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(data)

    images_by_target = collections.Counter()
    for source, target in {(r["source"], r["folder"]) for r in crops}:
        images_by_target[target] += 1
    layout = [r for r in crops if r["eye_rule"] == "layout" and r["disc_agrees"] in ("true", "false")]
    summary = {
        "folders": len(folders),
        "images_cropped_clean": images_by_target[CLEAN],
        "images_to_check": images_by_target[REVIEW],
        "images_not_cropped": len(skipped),
        "crops": {CLEAN: sum(r["folder"] == CLEAN for r in crops), REVIEW: sum(r["folder"] == REVIEW for r in crops)},
        "eye_rule": dict(collections.Counter(r["eye_rule"] for r in crops)),
        "review_reasons": dict(collections.Counter(f for r in crops if r["folder"] == REVIEW for f in r["flags"].split(";") if f)),
        "not_cropped_reasons": dict(collections.Counter(f for r in skipped for f in r["flags"].split(";") if f)),
        # How often 'left = OD' agrees with the optic-disc position (only where the disc side could be guessed).
        "layout_vs_disc_guess": {"compared": len(layout), "agree": sum(r["disc_agrees"] == "true" for r in layout)},
    }
    (args.out / INTERNAL / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Done. Clean crops: {args.out / CLEAN}   To check: {args.out / REVIEW}")
    print_summary(reconcile(args.input, args.out), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
