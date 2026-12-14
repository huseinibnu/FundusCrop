"""Layout of every output folder (CFP and OCT alike) - change names here only.

    <out>/
        crop/               the good crops: this is the data
        perlu_dicek/        crops to look at; move the good ones to crop/, delete the bad ones
        rekonsiliasi.html   which source images were not pulled out, and why
        _program/           the programs' own records (manifest, progress, counts). Leave it alone:
                            it lets an interrupted run continue and lets the reconciliation be redone.
"""
from __future__ import annotations

import shutil
from pathlib import Path

CLEAN = "crop"
REVIEW = "perlu_dicek"
INTERNAL = "_program"
REPORT = "rekonsiliasi.html"
PROGRESS = "progress.jsonl"


def internal(out: Path) -> Path:
    return Path(out) / INTERNAL


def prepare(out: Path, fresh: bool) -> None:
    """Create the output folders; with fresh=True first remove everything a previous run wrote."""
    out = Path(out)
    if fresh:
        for sub in (CLEAN, REVIEW, INTERNAL):
            shutil.rmtree(out / sub, ignore_errors=True)
        (out / REPORT).unlink(missing_ok=True)
    for sub in (CLEAN, REVIEW, INTERNAL):
        (out / sub).mkdir(parents=True, exist_ok=True)
