"""Streaming population statistics and strictly train-only normalisation.

Each stored pixel/time observation has equal weight within its channel. Chan's
parallel variance identity merges groups without averaging their standard deviations.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from oatf.protocol import canonical_sha256


class RunningMoments:
    def __init__(self, channels: int):
        self.count = 0
        self.mean = np.zeros(channels, dtype=np.float64)
        self.m2 = np.zeros(channels, dtype=np.float64)

    def update(self, array):
        x = np.asarray(array, dtype=np.float64)
        if x.ndim != 4 or x.shape[1] != len(self.mean) or x.size == 0:
            raise ValueError("Expected nonempty [T,C,H,W] with matching channels")
        if not np.isfinite(x).all():
            raise ValueError("NaN/Inf in original imagery; refusing to silently fit statistics")
        group = RunningMoments(len(self.mean))
        group.count = int(x.shape[0] * x.shape[2] * x.shape[3])
        group.mean = x.mean(axis=(0, 2, 3), dtype=np.float64)
        centered = x - group.mean[None, :, None, None]
        group.m2 = np.einsum("tchw,tchw->c", centered, centered, optimize=False)
        self.merge(group)
        return self

    def merge(self, other):
        if other.mean.shape != self.mean.shape:
            raise ValueError("Channel counts differ")
        if other.count == 0:
            return self
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean.copy()
            self.m2 = other.m2.copy()
            return self
        total = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + delta * delta * (self.count * other.count / total)
        self.mean += delta * (other.count / total)
        self.count = total
        return self

    @classmethod
    def from_dict(cls, data):
        result = cls(len(data["mean"]))
        result.count = int(data["count"])
        result.mean = np.asarray(data["mean"], dtype=np.float64)
        result.m2 = np.asarray(data["m2"], dtype=np.float64)
        return result

    def to_dict(self):
        if self.count <= 0:
            raise ValueError("Cannot freeze empty statistics")
        std = np.sqrt(np.maximum(self.m2 / self.count, 0))
        return {"count": self.count, "mean": self.mean.tolist(), "m2": self.m2.tolist(), "std": std.tolist()}


class TrainOnlyNormalizer:
    def __init__(self, stats_path, *, expected_training_ids, metadata_sha256,
                 experiment_fold, protocol_fingerprint):
        self.path = Path(stats_path)
        self.artifact = json.loads(self.path.read_text(encoding="utf-8"))
        a = self.artifact
        expected_ids = sorted(int(i) for i in expected_training_ids)
        if a.get("schema_version") != 1 or a.get("method") != "train_only_population":
            raise ValueError("Unsupported normalisation artifact")
        if a.get("experiment_fold") != experiment_fold:
            raise ValueError("Statistics belong to another experiment fold")
        if a.get("metadata_sha256") != metadata_sha256 or a.get("protocol_fingerprint") != protocol_fingerprint:
            raise ValueError("Statistics metadata/protocol identity mismatch")
        if a.get("training_patch_ids") != expected_ids:
            raise ValueError("Statistics do not cover exactly the expected training patch IDs")
        if a.get("training_patch_ids_sha256") != canonical_sha256(expected_ids):
            raise ValueError("Training patch IDs checksum mismatch")
        self.values = {}
        for modality, channels in {"S2": 10, "S1A": 3, "S1D": 3}.items():
            record = a["modalities"][modality]
            mean, std = (np.asarray(record[k], dtype=np.float64) for k in ("mean", "std"))
            if mean.shape != (channels,) or std.shape != (channels,) or int(record["count"]) <= 0:
                raise ValueError(f"Invalid {modality} statistics shape/count")
            if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 1e-8).any():
                raise ValueError(f"Nonfinite/degenerate {modality} statistics")
            self.values[modality] = (mean, std)

    def __call__(self, tensor, modality):
        import torch

        if tensor.ndim != 4 or tensor.dtype != torch.float32:
            raise ValueError("Normalisation expects a float32 [T,C,H,W] tensor")
        mean, std = self.values[modality]
        mean = torch.as_tensor(mean, dtype=tensor.dtype, device=tensor.device)[None, :, None, None]
        std = torch.as_tensor(std, dtype=tensor.dtype, device=tensor.device)[None, :, None, None]
        if tensor.shape[1] != mean.shape[1]:
            raise ValueError("Input channels differ from frozen normalisation statistics")
        # tensor is a fresh per-sample allocation, but leave the caller's tensor intact.
        return (tensor - mean) / std
