"""SICKLE S1+S2 data contract. Training does not require a GeoTIFF reader."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


BANDS = {"s1": ["VV", "VH"],
         "s2": ["B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"]}
CHANNELS = {key: len(v) for key, v in BANDS.items()}
WINDOW = (1, 183)
SIZE = 32
IGNORE = 255
FORMAT = "sickle-paddy-s1s2-v1"


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def check_partition(rows):
    """Validate all plot assignments globally, even when only loading one split."""
    owners, ids, plots = {}, set(), {}
    for r in rows:
        uid, split, plot = r["id"], r["split"], r["plot"]
        if type(uid) is not int or uid < 0 or uid in ids:
            raise ValueError(f"Invalid or repeated UNIQUE_ID {uid}")
        if type(plot) is not int or plot <= 0 or split not in ("train", "val", "test"):
            raise ValueError(f"Invalid plot or SPLIT for {uid}")
        if owners.setdefault(plot, split) != split:
            raise ValueError(f"PLOT_ID {plot} crosses splits")
        ids.add(uid)
        plots.setdefault(split, set()).add(plot)
    if not {"train", "val"} <= plots.keys():
        raise ValueError("Both train and val are required")
    return plots


def validate_sample(arrays):
    for key, channels in CHANNELS.items():
        x, t = arrays[key], arrays["dates_" + key]
        if (x.dtype != np.float32 or not np.isfinite(x).all() or x.ndim != 4
                or x.shape[1:] != (channels, SIZE, SIZE)):
            raise ValueError(f"Invalid {key} series")
        if (not len(x) or t.shape != (len(x),) or t.dtype != np.int64
                or t[0] < WINDOW[0] or t[-1] > WINDOW[1] or np.any(np.diff(t) <= 0)):
            raise ValueError(f"Invalid {key} acquisition dates")
    label = arrays["label"]
    if (label.dtype != np.uint8 or label.shape != (SIZE, SIZE)
            or not np.isin(label, [0, 1, IGNORE]).all() or not (label != IGNORE).any()):
        raise ValueError("Expected paddy/non-paddy labels with some valid pixels")


class SickleDataset(Dataset):
    channels = CHANNELS
    time_window = WINDOW
    num_classes = 2

    def __init__(self, root, split):
        self.root = Path(root)
        path = self.root / "manifest.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m sickle.prepare first.")
        index = json.loads(path.read_bytes())
        self.stats = index["stats"]
        if self.stats["format"] != FORMAT or self.stats["bands"] != BANDS:
            raise ValueError("Unsupported cache format or band order")
        records = index["records"]
        if self.stats["cache_sha256"] != digest(records):
            raise ValueError("SICKLE manifest checksum mismatch")
        partition = [{k: v for k, v in row.items() if k != "sha256"} for row in records]
        if self.stats["split_sha256"] != digest(partition):
            raise ValueError("SICKLE split checksum mismatch")
        plots = check_partition(records)
        self.splits = tuple(s for s in ("train", "val", "test") if s in plots)
        if split not in self.splits:
            raise ValueError(f"Split {split} unavailable. Present splits: {self.splits}")
        self.split = split
        self.records = [r for r in records if r["split"] == split]
        self.ids = [f"sickle_{r['id']}" for r in self.records]
        if len(self.records) != self.stats["split_counts"][split]:
            raise ValueError("Unexpected split count")
        if self.stats["class_counts"] != self.stats["pixel_counts"]["train"]:
            raise ValueError("Unexpected training class histogram")
        self.norm = {}
        for key, c in CHANNELS.items():
            mean, std = (np.array(self.stats[key][v], dtype=np.float32).reshape(1, c, 1, 1)
                         for v in ("mean", "std"))
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
                raise ValueError(f"Invalid {key} normalization")
            self.norm[key] = (mean, std)

    def __len__(self):
        return len(self.ids)

    def read_arrays(self, index):
        path = self.root / "tiles" / f"{self.records[index]['id']}.npz"
        with np.load(path, allow_pickle=False) as obj:
            arrays = {k: obj[k] for k in obj.files}
        validate_sample(arrays)
        return arrays

    def __getitem__(self, index):
        arrays = self.read_arrays(index)
        item = {"id": self.ids[index], "label": torch.from_numpy(arrays["label"].astype(np.int64))}
        for key, (mean, std) in self.norm.items():
            item[key] = torch.from_numpy((arrays[key] - mean) / std)
            item["dates_" + key] = torch.from_numpy(arrays["dates_" + key])
        return item


def sickle_collate(samples):
    batch = {"id": [s["id"] for s in samples], "label": torch.stack([s["label"] for s in samples])}
    for key in CHANNELS:
        dates = "dates_" + key
        batch[key] = pad_sequence([s[key] for s in samples], batch_first=True)
        batch[dates] = pad_sequence([s[dates] for s in samples], batch_first=True)
        lengths = torch.tensor([s[key].size(0) for s in samples])
        batch["mask_" + key] = torch.arange(batch[key].size(1))[None] < lengths[:, None]
    batch["modality_present"] = torch.stack([batch["mask_" + k].any(1) for k in CHANNELS], 1)
    return batch
