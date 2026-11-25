"""Small, auditable reader for the PASTIS-R GeoJSON metadata.

The semantic data layout follows VSainteuf/pastis-benchmark (MIT),
``code/dataloader.py``. Unlike its date-presence table, this reader keeps a
date for every original array frame, including repeated acquisition dates.
No geometry library is needed: the geometry is not used by this adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping


MODALITIES = ("S2", "S1A", "S1D")
CHANNELS = {"S2": 10, "S1A": 3, "S1D": 3}


def _integer(value: object, name: str) -> int:
    """Accept JSON integers and integer strings, never silently round floats."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got bool")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer: {value!r}") from exc
    if str(value) != str(result):
        raise ValueError(f"{name} must be an integer: {value!r}")
    return result


def _days(value: object, reference: date) -> int:
    text = str(value)
    if len(text) != 8 or not text.isdigit():
        raise ValueError(f"Expected acquisition date YYYYMMDD, got {value!r}")
    acquisition = date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return (acquisition - reference).days


def _date_sequence(value: object, reference: date, context: str):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{context}: invalid JSON date sequence") from exc
    if isinstance(value, dict):
        indexed = {}
        for key, acquisition in value.items():
            frame = _integer(key, f"{context} frame index")
            if frame in indexed:
                raise ValueError(f"{context}: repeated frame index {frame}")
            indexed[frame] = acquisition
        if sorted(indexed) != list(range(len(indexed))):
            raise ValueError(f"{context}: frame indices must be contiguous 0..T-1")
        raw_dates = [indexed[i] for i in range(len(indexed))]
    elif isinstance(value, list):
        raw_dates = value
    else:
        raise ValueError(f"{context}: expected a frame-index dictionary or date list")
    if not raw_dates:
        raise ValueError(f"{context}: empty sequence; missing-modality handling is a later model step")
    try:
        offsets = tuple(_days(d, reference) for d in raw_dates)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{context}: invalid acquisition date: {exc}") from exc
    # Python's sort is stable, so observations acquired on the same day retain
    # their original relative frame order. The image array uses this same order.
    order = tuple(sorted(range(len(offsets)), key=offsets.__getitem__))
    return tuple(offsets[i] for i in order), order


@dataclass(frozen=True)
class PatchRecord:
    patch_id: int
    fold: int
    dates: Mapping[str, tuple[int, ...]]
    frame_order: Mapping[str, tuple[int, ...]]


@dataclass(frozen=True)
class MetadataIndex:
    records: tuple[PatchRecord, ...]
    sha256: str
    by_id: Mapping[int, PatchRecord]

    def ids_for_folds(self, folds: Iterable[int]) -> list[int]:
        selected = set(folds)
        if not selected or not selected.issubset({1, 2, 3, 4, 5}):
            raise ValueError("folds must be a non-empty subset of 1..5")
        return [r.patch_id for r in self.records if r.fold in selected]


def load_metadata(root: str | Path, reference_date: str = "2018-09-01") -> MetadataIndex:
    """Read and hash ``root/metadata.geojson``; return patch-ID-sorted records.

    ``record.dates[modality]`` is already chronologically sorted. To preserve
    the image/date pairing, arrays MUST use ``record.frame_order[modality]``.
    """
    path = Path(root) / "metadata.geojson"
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    document = json.loads(raw.decode("utf-8-sig"))
    if document.get("type") != "FeatureCollection" or not isinstance(document.get("features"), list):
        raise ValueError(f"{path}: expected a GeoJSON FeatureCollection")
    reference = date.fromisoformat(reference_date)
    records = []
    seen = set()
    for feature in document["features"]:
        properties = feature.get("properties")
        if not isinstance(properties, dict):
            raise ValueError(f"{path}: feature has no properties dictionary")
        patch_id = _integer(properties.get("ID_PATCH"), "ID_PATCH")
        fold = _integer(properties.get("Fold"), f"patch {patch_id} Fold")
        if patch_id < 0 or patch_id in seen:
            raise ValueError(f"{path}: negative or repeated patch ID {patch_id}")
        if fold not in range(1, 6):
            raise ValueError(f"patch {patch_id}: Fold must be 1..5")
        seen.add(patch_id)
        dates, frame_order = {}, {}
        for modality in MODALITIES:
            context = f"patch {patch_id}/{modality}"
            dates[modality], frame_order[modality] = _date_sequence(
                properties.get(f"dates-{modality}"), reference, context
            )
        records.append(PatchRecord(patch_id, fold, dates, frame_order))
    if not records:
        raise ValueError(f"{path}: no patches found")
    records.sort(key=lambda r: r.patch_id)
    return MetadataIndex(tuple(records), digest, {r.patch_id: r for r in records})
