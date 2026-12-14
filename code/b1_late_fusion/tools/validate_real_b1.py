"""Run the production-width B1 on one real complete-date patch, without training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch
from oatf.data import PASTISAdapter, pastis_collate
from oatf.models import LateFusion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PROJECT.parents[1] / "datasets/PASTIS-R")
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/b1_validation/real_full_dates_cpu.json")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(1)
    config = json.loads((PROJECT / "configs/b1_late_fusion.json").read_text(encoding="utf-8"))
    dataset = PASTISAdapter(args.data_root, 1, "train", PROJECT / config["normalization_dir"] / "fold_1.json")
    batch = pastis_collate([dataset[0]])
    model = LateFusion(config["model"]).eval()
    started = time.monotonic()
    with torch.no_grad():
        result = model(batch, return_features=True)
    logits = result["logits"]
    if tuple(logits.shape) != (1, 19, 128, 128) or not bool(torch.isfinite(logits).all()):
        raise AssertionError("Invalid real-patch output")
    report = {"status": "passed", "scope": "Real complete-date 128x128 patch, production widths, CPU inference; no accuracy claim or training",
              "patch_id": int(batch["patch_id"][0]), "device": "cpu", "model_config": model.config,
              "inputs": {key: list(batch[key].shape) for key in ("s2", "s1a", "s1d")},
              "branch_features": {key: list(value.shape) for key, value in result["branch_features"].items()},
              "logits_shape": list(logits.shape), "parameters": sum(p.numel() for p in model.parameters()),
              "elapsed_seconds": time.monotonic() - started}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
