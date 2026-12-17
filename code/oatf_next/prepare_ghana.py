"""Check each Ghana tile and cache only the two input sensors in frame order."""
import argparse
import csv
import datetime
import hashlib
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def prepare_tile(args):
    source, cache, row = args
    tile = "ghana_" + row["id"]
    split = int(row["partition"])
    moments = {}
    with np.load(source / "npy" / (tile + ".npz")) as archive:
        for key, channels in (("s1", 3), ("s2", 10)):
            values = archive[key]
            dates = json.loads((source / key / f"{key}_{tile}.json").read_text())["dates"]
            if not dates or values.shape != (channels, 64, 64, len(dates)):
                raise ValueError(f"{tile}: inconsistent {key} shape or dates")
            for date in dates:
                datetime.date.fromisoformat(date)
            if not np.isfinite(values).all():
                raise ValueError(f"{tile}: nonfinite {key} observation")
            if split == 0:
                flat = np.asarray(values, dtype=np.float64).reshape(channels, -1)
                moments[key] = (flat.sum(1), np.square(flat).sum(1), flat.shape[1])
            # Preserve exactly the float32 values consumed by the dataset.
            if key == "s1":
                values = values.astype(np.float32, copy=False)
            output = cache / f"{key}_{tile}.npy"
            tmp = output.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.save(f, np.ascontiguousarray(np.moveaxis(values, 3, 0)), allow_pickle=False)
            os.replace(tmp, output)
    with np.load(source / "truth" / (tile + ".npz")) as z:
        if z["truth"].shape != (64, 64):
            raise ValueError(f"{tile}: invalid label shape")
        valid = int(np.count_nonzero((z["truth"] >= 1) & (z["truth"] <= 4)))
    return split, moments, valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    source = args.data_root.resolve() / "ghana"
    csv_path = source / "list_eval_partition.csv"
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    counts = [sum(r["partition"] == str(i) for r in rows) for i in range(3)]
    if counts != [2260, 298, 323] or len({r["id"] for r in rows}) != 2881:
        raise ValueError("Ghana split mismatch")
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    if (cache / "ready.json").exists():
        raise FileExistsError("Use a fresh cache directory for a new dataset")
    if shutil.disk_usage(cache).free < 22 * 2**30:
        raise OSError("Insufficient space for the Ghana array cache")
    sums = {m: np.zeros(c, dtype=np.float64) for m, c in (("s1", 3), ("s2", 10))}
    squares = {m: np.zeros_like(v) for m, v in sums.items()}
    pixels = {"s1": 0, "s2": 0}
    valid_pixels = [0, 0, 0]
    with ProcessPoolExecutor(args.workers) as pool:
        results = pool.map(prepare_tile, ((source, cache, r) for r in rows), chunksize=4)
        for i, (split, moments, valid) in enumerate(results, 1):
            for key, (total, sq, n) in moments.items():
                sums[key] += total
                squares[key] += sq
                pixels[key] += n
            valid_pixels[split] += valid
            if i % 200 == 0:
                print(f"validated {i}/{len(rows)}", flush=True)
    stats = {"split": "train", "region": "ghana", "num_grids": counts[0]}
    for key in sums:
        mean = sums[key] / pixels[key]
        std = np.sqrt(np.maximum(squares[key] / pixels[key] - mean**2, 1e-12))
        stats[key] = {"mean": mean.tolist(), "std": std.tolist(), "pixel_frames": pixels[key]}
    report = {"source": str(source), "split_sha256": digest, "grids": counts,
              "valid_pixels": valid_pixels, "arrays": len(rows) * 2}
    if valid_pixels != [459352, 56671, 59256]:
        raise ValueError(f"Unexpected label counts {valid_pixels}")
    (cache / "train_stats.json").write_text(json.dumps(stats, indent=2))
    (cache / "ready.tmp").write_text(json.dumps(report, indent=2))
    (cache / "ready.tmp").replace(cache / "ready.json")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
