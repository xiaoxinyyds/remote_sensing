"""Prepare seasonal S1+S2 sequences and paddy labels from the SICKLE distribution."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date, datetime
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .cache import build_cache
from .dataset import BANDS, IGNORE, SIZE, WINDOW, SickleDataset, check_partition

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
TABLE = "sickle_dataset_tabular.csv"


def as_integer(value):
    from decimal import Decimal
    v = Decimal(str(value).strip())
    if not v.is_finite() or v != v.to_integral_value():
        raise ValueError(f"Expected an integral value, got {value!r}")
    return int(v)


def table(raw, public_only):
    path = raw / TABLE
    required = {"UNIQUE_ID", "PLOT_ID", "SPLIT", "STANDARD_SEASON", "YEAR"}
    rows, counts, ids = [], Counter(), set()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing columns in {TABLE}: {sorted(missing)}")
        for record in reader:
            uid, split = as_integer(record["UNIQUE_ID"]), record["SPLIT"].strip().lower()
            if uid < 0 or uid in ids or split not in ("train", "val", "test"):
                raise ValueError(f"Bad UNIQUE_ID or split for {uid}")
            ids.add(uid)
            counts[split] += 1
            # Public test rows redact plot IDs and have no 10m masks.
            if public_only and split == "test" and not record["PLOT_ID"].strip():
                continue
            season = record["STANDARD_SEASON"].strip().lower().split("-")[0].strip()[:3]
            day = date(as_integer(record["YEAR"]), MONTHS.index(season) + 1, 1)
            rows.append({"id": uid, "plot": as_integer(record["PLOT_ID"]),
                         "start": day.isoformat(), "split": split})
    check_partition(rows)
    source = {"table_sha256": sha256(path.read_bytes()).hexdigest(),
              "csv_counts": dict(counts), "public_only": public_only}
    if public_only:
        rows = [r for r in rows if r["split"] != "test"]
    return sorted(rows, key=lambda r: r["id"]), source


def inventory(raw, rows):
    issues, counts = [], Counter()
    for r in rows:
        uid = str(r["id"])
        path = raw / "masks" / "10m" / f"{uid}.tif"
        if not path.is_file():
            issues.append(path)
        for sensor in BANDS:
            folder = raw / "images" / sensor.upper() / "npy" / uid
            n = sum(1 for path in folder.glob("*.npz") if path.is_file())
            if not n:
                issues.append(folder)
            counts[sensor] += n
    if issues:
        examples = ", ".join(str(p) for p in issues[:4])
        raise FileNotFoundError(f"{len(issues)} missing masks or empty sensor directories. Examples: {examples}")
    return dict(counts)


def resize(band):
    """Nearest-neighbour index convention for the native 10 m target grid."""
    if band.ndim != 2 or min(band.shape) < 1 or not np.isfinite(band).all():
        raise ValueError("Invalid or nonfinite band")
    h, w = band.shape
    if (h, w) == (SIZE, SIZE):
        return band
    return band[np.ix_(np.arange(SIZE) * h // SIZE, np.arange(SIZE) * w // SIZE)]


def labels(path, allowed_plots, quality):
    try:
        import rasterio
    except ImportError as exc:
        raise ImportError("Install rasterio for the one-time SICKLE conversion") from exc
    with rasterio.open(path) as src:
        masks = src.read((1, 2), masked=True).filled(0)
    plot, crop = [resize(v) for v in masks]
    if not (np.all(plot == np.floor(plot)) and np.all(crop == np.floor(crop))):
        raise ValueError("Non-integer plot or crop code")
    # Band 1 is a plot id, band 2 is a 1-based crop code. Plot borders can cross splits.
    visible = np.isin(plot, list(allowed_plots))
    valid = (crop > 0) & (crop != 255) & (crop != 65535) & (plot > 0)
    quality["pixels_other_plots"] += int((valid & ~visible).sum())
    y = np.full(plot.shape, IGNORE, dtype=np.uint8)
    y[valid & visible] = (crop[valid & visible] == 1).astype(np.uint8)
    return y


def acquisition(path, sensor):
    fields = path.stem.split("_")
    col = 4 if sensor == "s1" else int(fields[0].startswith("T"))
    if col >= len(fields) or len(fields[col]) < 8:
        raise ValueError(f"Unrecognized {sensor} filename {path.name}")
    return datetime.strptime(fields[col][:8], "%Y%m%d").date()


def read_series(raw, row, sensor, quality):
    folder = raw / "images" / sensor.upper() / "npy" / str(row["id"])
    start = date.fromisoformat(row["start"])
    sequence = {}
    for path in sorted(folder.glob("*.npz")):
        day = (acquisition(path, sensor) - start).days + 1
        if not WINDOW[0] <= day <= WINDOW[1]:
            quality[sensor + "_outside_window"] += 1
            continue
        if day in sequence:
            quality[sensor + "_duplicate_day"] += 1
            continue
        with np.load(path, allow_pickle=False) as npz:
            bands = BANDS[sensor]
            # Check the first model input at native scale, VV or 10 m B2.
            # B1 is not a model input and its coarse borders can blank a full season.
            first = bands[0]
            if sensor == "s2":
                quality["s2_quality_band_B2"] += 1
            check = npz[first]
            if not check.size or not np.isfinite(check).all():
                raise ValueError(f"Invalid quality band {first} in {path.name}")
            if np.mean(check == 0) >= 0.25:
                quality[sensor + "_zero_fraction"] += 1
                continue
            missing = set(bands) - set(npz.files)
            if missing:
                raise ValueError(f"{path.name} lacks {sorted(missing)}")
            sequence[day] = np.stack([resize(npz[b]) for b in bands]).astype(np.float32)
    if not sequence:
        raise ValueError(f"No usable {sensor} frames in {folder}")
    dates = sorted(sequence)
    return np.stack([sequence[d] for d in dates]), np.asarray(dates, dtype=np.int64)


def read_tile(raw, row, allowed_plots, quality):
    tile = {"label": labels(raw / "masks" / "10m" / f"{row['id']}.tif", allowed_plots, quality)}
    for sensor in BANDS:
        tile[sensor], tile["dates_" + sensor] = read_series(raw, row, sensor, quality)
    return tile


def inspect_cache(out):
    """Validate the manifest, every tile digest and all decoded arrays."""
    first = SickleDataset(out, "train")
    for split in first.splits:
        dataset = first if split == "train" else SickleDataset(out, split)
        pixel_counts = np.zeros(2, dtype=np.int64)
        frame_counts = Counter()
        total = {sensor: np.zeros(len(bands)) for sensor, bands in BANDS.items()}
        sq = {key: np.zeros_like(value) for key, value in total.items()}
        for i, row in enumerate(dataset.records):
            path = out / "tiles" / f"{row['id']}.npz"
            if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Tile checksum mismatch: {path}")
            sample = dataset.read_arrays(i)
            valid = sample["label"]
            pixel_counts += np.bincount(valid[valid != IGNORE], minlength=2)
            for sensor in BANDS:
                frame_counts[sensor] += len(sample[sensor])
                if split == "train":
                    x = sample[sensor].astype(np.float64)
                    total[sensor] += x.sum((0, 2, 3))
                    sq[sensor] += np.square(x).sum((0, 2, 3))
        if (list(pixel_counts) != first.stats["pixel_counts"][split]
                or frame_counts != first.stats["frame_counts"][split]):
            raise ValueError(f"Cached coverage mismatch: {split}")
        if split == "train":
            for sensor in BANDS:
                spec = first.stats[sensor]
                n = frame_counts[sensor] * SIZE * SIZE
                mean = total[sensor] / n
                std = np.sqrt(np.maximum(sq[sensor] / n - mean**2, 0))
                if (n != spec["count"] or not np.allclose(mean, spec["mean"], rtol=1e-8)
                        or not np.allclose(std, spec["std"], rtol=1e-8)):
                    raise ValueError(f"Training statistics mismatch: {sensor}")
    return first.stats


def prepare(raw, out, toy=False, public_only=False, inventory_only=False):
    rows, source = table(raw, public_only)
    source["raw_frames"] = inventory(raw, rows)
    print(json.dumps(source, indent=2), flush=True)
    if "test" not in {r["split"] for r in rows}:
        print("No labelled test split. Report validation scores only.")
    if inventory_only:
        return source
    kind = "toy" if toy or "toy" in raw.name.lower() else "official"
    if kind == "official" and not public_only and "test" in source["csv_counts"] and len(rows) != 2370:
        raise ValueError("Expected 2,370 rows for the complete published benchmark. For a sample use --toy.")
    return build_cache(out, rows, partial(read_tile, raw), kind, source)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw", type=Path, help=f"Directory containing {TABLE}")
    cli.add_argument("--out", type=Path, help="Separate cache directory")
    cli.add_argument("--toy", action="store_true", help="Mark a small example as non-benchmark data")
    cli.add_argument("--public-only", action="store_true", help="Ignore withheld test rows, keep train/val")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--inventory", action="store_true", help="Inspect raw layout without writing a cache")
    mode.add_argument("--check", action="store_true", help="Check every file in an existing --out cache")
    args = cli.parse_args()
    if not args.inventory and args.out is None:
        cli.error("--out is required unless using --inventory")
    if args.check:
        stats = inspect_cache(args.out)
    else:
        if args.raw is None:
            cli.error("--raw is required for inventory and conversion")
        stats = prepare(args.raw, args.out, args.toy, args.public_only, args.inventory)
        if args.inventory:
            return
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
