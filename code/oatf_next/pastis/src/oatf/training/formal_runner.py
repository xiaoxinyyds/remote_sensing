"""Training progress and example-patch output from the archived PASTIS runner."""
from datetime import datetime, timezone
import json
import os
import time

import numpy as np
import torch

from .checkpoint import atomic_json


def _save_prediction(path, example):
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, patch_id=np.int64(example["patch_id"] if example["patch_id"] is not None else -1), prediction=example["prediction"].numpy(),
                            ground_truth=example["ground_truth"].numpy(),
                            valid_mask=(example["ground_truth"] != -100).numpy())
    os.replace(temporary, path)


class RunReporter:
    def __init__(self, run_dir, *, interval, epochs, device):
        self.run_dir = run_dir
        self.interval = interval
        self.epochs = epochs
        self.device = device
        self.started = time.monotonic()
        self.last_progress = -float("inf")
        self.context = {"epoch": 0, "epochs": epochs, "best_val_miou": None, "best_epoch": None}

    def log(self, message):
        timestamp = datetime.now(timezone.utc).isoformat()
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        with (self.run_dir / "console.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def event(self, event):
        with (self.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"timestamp_utc": datetime.now(timezone.utc).isoformat(), **event}, allow_nan=False) + "\n")

    def write(self, phase, details=None, *, force=False, status="running"):
        now = time.monotonic()
        if not force and now - self.last_progress < self.interval:
            return
        self.last_progress = now
        progress = {
            "status": status, "phase": phase, **self.context, **(details or {}),
            "elapsed_seconds_run": now - self.started,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if self.device.type == "cuda":
            progress["gpu_memory_allocated_mib"] = torch.cuda.memory_allocated(self.device) / 2**20
            progress["gpu_peak_allocated_mib"] = torch.cuda.max_memory_allocated(self.device) / 2**20
        atomic_json(self.run_dir / "progress.json", progress)
        if details and "batch" in details:
            loss = details.get("loss")
            self.log(f"{phase} epoch={progress['epoch']}/{self.epochs} batch={details['batch']}/{details['total_batches']} "
                     f"loss={loss if loss is None else round(loss, 6)} ETA_phase_s={round(details.get('eta_seconds', 0), 1)}")
