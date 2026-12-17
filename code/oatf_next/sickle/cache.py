"""Write a complete data manifest only after every tile has been validated."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .dataset import BANDS, CHANNELS, FORMAT, IGNORE, WINDOW, check_partition, digest, validate_sample


def build_cache(out, rows, read_tile, source_kind, source):
    plots = check_partition(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use an empty, separate cache directory: {out}")
    tiles = out / "tiles"
    tiles.mkdir()
    counts = Counter(r["split"] for r in rows)
    totals = {k: [np.zeros(c), np.zeros(c), 0] for k, c in CHANNELS.items()}
    hist = {split: np.zeros(2, np.int64) for split in plots}
    frames = {split: Counter() for split in plots}
    records = []
    quality = Counter()
    for i, r in enumerate(rows, start=1):
        split = r["split"]
        try:
            arrays = read_tile(r, plots[split], quality)
            validate_sample(arrays)
        except Exception as exc:
            raise ValueError(f"{split} UNIQUE_ID {r['id']}: {exc}") from exc
        y = arrays["label"]
        hist[split] += np.bincount(y[y != IGNORE], minlength=2)
        for key, c in CHANNELS.items():
            frames[split][key] += len(arrays[key])
            if split != "train":
                continue
            x = np.moveaxis(arrays[key], 1, 0).reshape(c, -1).astype(np.float64)
            totals[key][0] += x.sum(1)
            totals[key][1] += np.square(x).sum(1)
            totals[key][2] += x.shape[1]
        path = tiles / f"{r['id']}.npz"
        np.savez(path, **arrays)
        records.append({**r, "sha256": sha256(path.read_bytes()).hexdigest()})
        if i % 100 == 0:
            print(f"SICKLE {i}/{len(rows)}", flush=True)
    if not hist["train"].all():
        raise ValueError("Training data do not contain both classes")
    stats = {
        "format": FORMAT, "source_kind": source_kind, "synthetic": source_kind == "synthetic",
        "source": source, "bands": BANDS, "time_window": list(WINDOW),
        "class_counts": hist["train"].tolist(), "classes": ["non_paddy", "paddy"],
        "split_counts": dict(counts), "plot_counts": {k: len(v) for k, v in plots.items()},
        "pixel_counts": {k: v.tolist() for k, v in hist.items()}, "frame_counts": frames,
        "quality": dict(quality), "split_sha256": digest(rows), "cache_sha256": digest(records)
    }
    for k, (total, squares, n) in totals.items():
        mean = total / n
        std = np.maximum(squares / n - mean**2, 0)**0.5
        if not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError(f"Degenerate training statistics in {k}")
        stats[k] = {"mean": mean.tolist(), "std": std.tolist(), "count": n}
    tmp = out / "manifest.tmp"
    tmp.write_text(json.dumps({"stats": stats, "records": records}, indent=2, allow_nan=False),
                   encoding="utf-8")
    tmp.replace(out / "manifest.json")
    return stats
