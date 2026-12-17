"""Deterministic cursor, RNG state and atomic writers from the validated Ghana run."""
import json, random, os, shutil
from pathlib import Path
import numpy as np
import torch

def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


class EpochSampler(torch.utils.data.Sampler):
    """按 seed + 轮号重建样本顺序。游标由已处理样本数决定，独立于 worker 预取。"""

    def __init__(self, dataset, seed):
        self.size = len(dataset)
        self.seed = seed
        self.set_epoch(1)

    def set_epoch(self, epoch, offset=0):
        if not 0 <= offset <= self.size:
            raise ValueError(f"无效的样本游标 {offset}/{self.size}")
        self.epoch = epoch
        self.offset = offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch - 1)
        order = torch.randperm(self.size, generator=generator)
        return iter(order[self.offset:].tolist())

    def __len__(self):
        return self.size - self.offset


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def _snapshot(source, target):
    tmp = target.with_suffix(".pt.tmp")
    shutil.copyfile(source, tmp)
    os.replace(tmp, target)


def _rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


