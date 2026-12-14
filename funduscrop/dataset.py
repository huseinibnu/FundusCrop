"""Reading the exported folder: ``<root>/<study>/<uid>.jpg`` with an optional DICOM-JSON sidecar ``<uid>.json``.

Privacy: from the sidecar only tag 0008103E (SeriesDescription, e.g. "OD", "OS", "FF ODS") is read.
Patient tags (name, ID, birth date, sex, institution, physicians) are never read, stored or copied.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

SERIES_TAG = "0008103E"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def iter_images(root: Path) -> list[str]:
    """Relative POSIX paths of every image under ``root``, sorted for a stable order."""
    root = Path(root)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file())


def series_description(image_path: Path) -> str:
    sidecar = Path(image_path).with_suffix(".json")
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
        value = (data.get(SERIES_TAG, {}).get("Value") or [""])[0]
        return str(value).strip().upper()
    except (OSError, ValueError, AttributeError, IndexError):
        return ""


def _tokens(description: str) -> set[str]:
    return set(re.split(r"[^A-Z0-9]+", description.upper())) - {""}


def expected_eyes(description: str) -> int | None:
    """2 for ODS/OU, 1 for OD or OS, None when the description says nothing about the eye."""
    tokens = _tokens(description)
    if tokens & {"ODS", "OU"} or {"OD", "OS"} <= tokens:
        return 2
    if tokens & {"OD", "OS"}:
        return 1
    return None


def series_laterality(description: str) -> str | None:
    tokens = _tokens(description)
    if expected_eyes(description) != 1:
        return None
    return "OD" if "OD" in tokens else "OS"


def resolve_inside(root: Path, rel_path: str) -> Path:
    """Join ``rel_path`` to ``root`` and refuse anything that escapes it."""
    root = Path(root).resolve()
    path = (root / rel_path).resolve()
    if root != path and root not in path.parents:
        raise ValueError("Path is outside the input folder.")
    return path
