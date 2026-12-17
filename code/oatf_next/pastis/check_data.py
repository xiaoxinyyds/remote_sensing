"""Validate fixed folds and optionally run a reduced CPU pipeline in a temporary directory."""
from pathlib import Path
import argparse
from importlib import import_module
import json
import tempfile

import torch

import train_v2
from oatf.nextstage import runner
from oatf.nextstage.data import build_loader


def check_folds(root):
    cfg = json.loads((train_v2.ROOT / "configs/rsff.json").read_bytes())
    universe, tested = None, set()
    for fold in range(1, 6):
        splits = {}
        for name in ("train", "val", "test"):
            ds = build_loader(cfg, root, fold, name, num_workers=0).dataset
            splits[name] = set(ds.patch_ids)
            if len(splits[name]) != len(ds):
                raise ValueError(f"Fold {fold} contains duplicate patches in {name}")
        seen = set().union(*splits.values())
        if universe is None:
            universe = seen
        if seen != universe or len(seen) != sum(map(len, splits.values())):
            raise ValueError(f"Fold {fold} contains overlapping or inconsistent splits")
        if tested.intersection(splits["test"]):
            raise ValueError(f"Test split reused at fold {fold}")
        tested.update(splits["test"])
        print(f"Fold {fold}", {k: len(v) for k, v in splits.items()}, flush=True)
    if tested != universe:
        raise ValueError("Missing test patches")


def reduced_cpu_run(root, method, directory):
    cfg = json.loads((train_v2.ROOT / "configs" / (method + ".json")).read_bytes())
    adapter = import_module("v2_models." + cfg["adapter"])
    cfg["training"]["batch_size"] = 2
    if cfg["adapter"] == "rsff":
        size = 64
        cfg["model"].update(rsff_input_size=size, rsff_slots=3)
    else:
        size = 16
        cfg["model"].update(image_size=size, row_chunk=8)
    config_path = directory / "reduced.json"
    config_path.write_text(json.dumps(cfg), encoding="utf-8")

    def limited_loader(*args, **kwargs):
        loader = build_loader(*args, **kwargs)
        collate = loader.collate_fn
        def limited_collate(samples):
            for sample in samples:
                offsets = slice(64 - size // 2, 64 + size // 2)
                sample["label"] = sample["label"][..., offsets, offsets].contiguous()
                for stream in ("s2", "s1a", "s1d"):
                    sample[stream] = sample[stream][:3, :, offsets, offsets].contiguous()
                    for prefix in ("mask_", "dates_"):
                        sample[prefix + stream] = sample[prefix + stream][:3]
            return collate(samples)
        loader.collate_fn = limited_collate
        return loader

    args = runner.build_parser().parse_args([
        "--config", str(config_path), "--data-root", str(root), "--run-dir", str(directory),
        "--device", "cpu", "--epochs", "1", "--resume", "auto", "--test-after-training",
        "--max-train-batches", "1", "--max-val-batches", "1", "--max-test-batches", "1",
        "--num-workers", "0",
    ])
    results = []
    for _ in range(2):
        report = runner.run_training(args, model_factory=adapter.build_model, loader_factory=limited_loader)
        if report["status"] != "complete" or report["formal_result"]:
            raise ValueError(f"Invalid smoke report for {method}")
        results.append((report["checkpoint_sha256"], report["scenarios"]["none"]["confusion_matrix"]))
    if results[0] != results[1]:
        raise ValueError(f"Inconsistent checkpoint or predictions after resume for {method}")
    print(f"{method} reduced CPU training, validation, test and resume passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_folds(args.data_root)
    if args.cpu_smoke:
        for name in ("rsff", "anysat_tiny"):
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
                reduced_cpu_run(args.data_root, name, Path(directory))
