"""Offline AnySat preflight. Use the training readers without allocating a model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import functools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
SPLITS = ("train", "val", "test")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def header(fp, size, expected, name):
    """Read just the numerical array header and compare the declared payload length."""
    fmt = np.lib.format
    version = fmt.read_magic(fp)
    require(version in ((1, 0), (2, 0)), f"{name} unsupported NPY version {version}")
    reader = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    shape, _, dtype = reader(fp)
    require(dtype.kind in "iuf" and shape == expected, f"{name} got {shape} {dtype}, expected {expected}")
    require(fp.tell() + math.prod(shape) * dtype.itemsize == size, f"{name} invalid payload length")


def label_histogram(array, side, highest, name):
    require(array.shape == (side, side) and array.dtype.kind in "iuf", f"{name} invalid label shape or type")
    require(np.isfinite(array).all() and array.min() >= 0 and array.max() <= highest
            and (array.dtype.kind != "f" or np.equal(array, np.floor(array)).all()),
            f"{name} labels outside 0..{highest} or non-integral")
    return np.bincount(array.ravel().astype(np.int64), minlength=highest + 1)


def check_sample(batch, channels, side, classes, ignore, name):
    """Exercise the actual normalization, temporal collator and label mapping."""
    y = batch["label"]
    require(y.shape == (1, side, side) and y.dtype == torch.int64 and
            ((y == ignore) | ((y >= 0) & (y < classes))).all().item(), f"{name} label mapping")
    for stream, count in channels.items():
        x, dates, mask = (batch[key] for key in (stream, "dates_" + stream, "mask_" + stream))
        require(x.ndim == 5 and x.shape[0] == 1 and x.shape[1] > 0 and
                tuple(x.shape[2:]) == (count, side, side) and x.dtype == torch.float32 and
                torch.isfinite(x).all().item(), f"{name} {stream} invalid image series")
        require(dates.shape == mask.shape == x.shape[:2] and dates.dtype == torch.int64 and
                mask.dtype == torch.bool and mask.all().item(), f"{name} {stream} invalid dates/mask")


def validate_pastis(root):
    sys.path.insert(0, str(BASE / "pastis" / "src"))
    from oatf.data import pastis_adapter
    from oatf.data.metadata import CHANNELS
    from oatf.nextstage.data import build_loader

    cfg = json.loads((BASE / "pastis/configs/anysat.json").read_bytes())
    # Test coverage and GT marginals from protocol/frozen/pastis_v21.json.
    by_fold = {
        1: (496, 7300541), 2: (487, 7254310), 3: (494, 7307508),
        4: (474, 7040027), 5: (482, 7120106),
    }
    label_counts = [
        15907494, 7289116, 2733960, 3451442, 810895, 705329, 254693, 395551,
        1108797, 324825, 294045, 419760, 373283, 111600, 635561, 420060,
        412080, 207035, 166966,
    ]
    require((root / "metadata.geojson").is_file(), f"{root} must contain metadata.geojson")
    tested, tests = set(), {}
    channels = {k.lower(): c for k, c in CHANNELS.items()}
    # The 15 loaders all read the same immutable GeoJSON. Cache during this check only.
    original = pastis_adapter.load_metadata
    pastis_adapter.load_metadata = functools.lru_cache(maxsize=1)(original)
    try:
        for fold in range(1, 6):
            parts = {}
            for split in SPLITS:
                loader = build_loader(cfg, root, fold, split, num_workers=0)
                ds = loader.dataset
                parts[split] = set(ds.patch_ids)
                require(len(parts[split]) == len(ds) > 0, f"Fold {fold} invalid {split}")
                if fold == 1:
                    records = ds.metadata.records
                    check_sample(loader.collate_fn([ds[0]]), channels, 128, 19, -100, f"Fold {fold} {split}")
            require(len(records) == len(set.union(*parts.values())) == sum(map(len, parts.values())) == 2433,
                    f"Fold {fold} incomplete or overlapping split")
            require(not tested.intersection(parts["test"]), f"Fold {fold} repeated test patch")
            tests[fold] = parts["test"]
            tested.update(tests[fold])
            print(f"Fold {fold} train/val/test", *(len(parts[s]) for s in SPLITS), flush=True)
    finally:
        pastis_adapter.load_metadata = original
    require(tested == {r.patch_id for r in records}, "Five-fold coverage mismatch")

    def inspect(record):
        pid = record.patch_id
        for key, count in CHANNELS.items():
            path = root / ("DATA_" + key) / f"{key}_{pid}.npy"
            with path.open("rb") as fp:
                header(fp, os.fstat(fp.fileno()).st_size, (len(record.dates[key]), count, 128, 128), path)
        label = root / "ANNOTATIONS" / f"TARGET_{pid}.npy"
        raw = np.load(label, allow_pickle=False)
        return pid, label_histogram(raw[0] if raw.ndim == 3 else raw, 128, 19, label)[:19]

    print("Checking all required PASTIS-R arrays and semantic labels...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = dict(pool.map(inspect, records))
    for fold, (patches, pixels) in by_fold.items():
        ids = tests[fold]
        require(len(ids) == patches and sum(counts[i].sum() for i in ids) == pixels,
                f"Fold {fold} test label coverage mismatch")
    require(np.array_equal(sum(counts.values()), label_counts),
            "PASTIS-R label histogram mismatch")
    print("PASTIS-R OK | 2433 patches, 7299 image headers, 2433 masks, 5 folds, real S2/S1A/S1D samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["pastis"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    start = time.monotonic()
    validate_pastis(args.root.expanduser().resolve())
    print(f"Validation elapsed {time.monotonic() - start:.1f}s", flush=True)
