"""CFP: find the fundus field(s) in one image and say whether the result can be trusted.

Used by autocrop.py for every image. Only the file path, the SeriesDescription (OD/OS/ODS) and the
circle geometry are kept - no patient data.
"""
from __future__ import annotations

import time
from pathlib import Path

from . import detect as det
from .dataset import expected_eyes, resolve_inside, series_description, series_laterality


def flags_for(fields: list[det.Field], expected: int | None, rect_like: bool) -> list[str]:
    """Reasons to look at a result before using it (any flag -> perlu_dicek)."""
    flags = []
    if not fields:
        flags.append("no_fundus_field")
    elif expected is not None and len(fields) != expected:
        flags.append("count_mismatch")
    if any(f.score < det.CONFIDENT_SCORE for f in fields):
        flags.append("low_confidence")
    if (rect_like and not fields) or any(f.white_fraction > det.NON_FUNDUS_WHITE for f in fields):
        flags.append("possible_non_fundus")
    if any(f.brightness < det.DARK_FIELD for f in fields):
        flags.append("dark_image")
    return flags


def propose_image(root: Path, rel_path: str) -> dict:
    """Detect the fundus field(s) of ``root/rel_path``; circles are in original-image pixels."""
    started = time.perf_counter()
    path = resolve_inside(root, rel_path)
    series = series_description(path)
    record = {"rel_path": rel_path, "series": series, "expected": expected_eyes(series),
              "series_laterality": series_laterality(series), "fields": [], "flags": [], "info": []}
    try:
        work, size = det.read_working(path)
    except Exception:   # unreadable / truncated file
        record.update(width=None, height=None, flags=["unreadable"], status="needs_review", background=None)
        return record
    found = det.detect(work)
    fields = [det.to_original(f, found.work_shape, size) for f in found.fields]
    flags = flags_for(fields, record["expected"], found.rect_like)
    lat = record["series_laterality"]
    if lat and len(fields) == 1 and fields[0].laterality_guess and fields[0].laterality_guess != lat:
        record["info"].append("laterality_conflict")
    record.update(width=size[0], height=size[1], background=found.background, fields=[f.to_dict() for f in fields],
                  flags=flags, status="needs_review" if flags else "auto_ok", metrics=found.metrics,
                  ms=round((time.perf_counter() - started) * 1000))
    return record
