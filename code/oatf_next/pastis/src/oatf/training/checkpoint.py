"""Atomic checkpoints, epoch-boundary random-state restoration and run locking."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_torch_save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temp.open("wb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def load_checkpoint(path, *, device="cpu"):
    # Only load checkpoints created by this project or another explicitly
    # trusted source; RNG/optimizer state requires more than tensor-only loading.
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    if checkpoint.get("checkpoint_version") != 1:
        raise ValueError("Unsupported checkpoint version")
    return checkpoint


def capture_rng_state(loader, device):
    device = torch.device(device)
    loaders = loader if isinstance(loader, dict) else None
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        "loader_generator": loader.generator.get_state() if getattr(loader, "generator", None) is not None else None,
        "loader_generators": {key: value.generator.get_state() for key, value in loaders.items()
                              if getattr(value, "generator", None) is not None} if loaders is not None else None,
    }


def restore_rng_state(state, loader, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state.get("torch_cuda") is not None:
        if torch.device(device).type != "cuda":
            raise ValueError("CUDA checkpoint random state cannot be restored on a CPU run")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
    if state.get("loader_generator") is not None:
        if getattr(loader, "generator", None) is None:
            raise ValueError("Checkpoint has loader random state, but current loader has no generator")
        loader.generator.set_state(state["loader_generator"].cpu())
    if state.get("loader_generators") is not None:
        if not isinstance(loader, dict) or set(state["loader_generators"]) != set(loader):
            raise ValueError("Checkpoint loader generator names do not match the current train/val loaders")
        for key, value in state["loader_generators"].items():
            loader[key].generator.set_state(value.cpu())


class RunLock:
    """Hold an OS lock for this run directory for the entire process."""
    def __init__(self, run_dir):
        self.path = Path(run_dir) / ".training.lock"
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                if self.stream.read(1) == b"":
                    self.stream.write(b"0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.stream.close()
            raise RuntimeError(f"Another writer is using this run directory: {self.path.parent}") from exc
        return self

    def __exit__(self, *exc):
        if self.stream is not None:
            self.stream.close()
