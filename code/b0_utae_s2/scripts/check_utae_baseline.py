"""Run disposable U-TAE training steps to check memory; do not save weights."""

import argparse
import ast
import json
import math
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT / "code" / "utae-paps"
sys.path.insert(0, str(REPOSITORY))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--dataset_folder", type=Path, default=PROJECT / "datasets" / "PASTIS-R")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be positive")
    if args.steps < 1:
        parser.error("--steps must be positive")

    import numpy as np
    import torch
    import train_semantic as baseline
    from src import model_utils, utils
    from src.dataset import PASTIS_Dataset
    from src.learning.weight_init import weight_init

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use the project's .venv Python.")

    config = baseline.parser.parse_args([
        "--dataset_folder", str(args.dataset_folder),
        "--batch_size", str(args.batch_size),
        "--num_workers", "0", "--display_step", "1", "--fold", "1",
    ])
    for key in baseline.list_args:
        setattr(config, key, ast.literal_eval(getattr(config, key)))
    np.random.seed(config.rdm_seed)
    torch.manual_seed(config.rdm_seed)

    print("Loading S2 training folds [1, 2, 3] ...", flush=True)
    dataset = PASTIS_Dataset(
        folder=str(args.dataset_folder), norm=True, target="semantic",
        folds=[1, 2, 3], sats=["S2"],
    )

    def sequence_length(value):
        return len(json.loads(value) if isinstance(value, str) else value)

    lengths = dataset.meta_patch["dates-S2"].map(sequence_length).to_numpy()
    sample_index = int(lengths.argmax())
    sample = dataset[sample_index]
    (images, dates), labels = sample
    assert images.ndim == 4 and images.shape[1:] == (10, 128, 128)
    assert len(dates) == len(images)
    assert labels.shape == (128, 128)
    assert torch.isfinite(images).all() and 0 <= labels.min() <= labels.max() <= 19
    print(f"Training samples: {len(dataset)}", flush=True)
    print(f"Longest S2 sample: patch {int(dataset.id_patches[sample_index])}, shape {tuple(images.shape)}", flush=True)
    print(f"Label shape: {tuple(labels.shape)}, classes: {sorted(labels.unique().tolist())}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Diagnostic batch size: {args.batch_size}", flush=True)
    print(f"{args.steps} forward/backward/Adam steps; no checkpoint will be written.", flush=True)

    # Repeating the longest sample checks memory usage at the requested batch size.
    # It is only a diagnostic batch, not an experiment or an evaluation dataset.
    batch = utils.pad_collate([sample] * args.batch_size, pad_value=config.pad_value)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()
    model = model_utils.get_model(config, mode="semantic").to(device)
    model.apply(weight_init)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    weights = torch.ones(config.num_classes, device=device)
    weights[config.ignore_index] = 0
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    metrics = baseline.iterate(
        model, [batch] * args.steps, criterion, config, optimizer=optimizer,
        mode="train", device=device,
    )
    torch.cuda.synchronize()
    assert math.isfinite(metrics["train_loss"]), "Loss is not finite"
    assert all(torch.isfinite(p).all().item() for p in model.parameters()), "Nonfinite parameters"

    report = {
        "checked_at": datetime.now().astimezone().isoformat(),
        "python": sys.executable,
        "versions": {p: version(p) for p in ["torch", "torch-scatter", "numpy", "pandas", "geopandas", "torchnet", "visdom", "setuptools"]},
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size,
        "diagnostic_steps": args.steps,
        "patch_id": int(dataset.id_patches[sample_index]),
        "sample_shape_TCHW": list(images.shape),
        "train_samples": len(dataset),
        "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 1024**3,
        "diagnostic_metrics": metrics,
        "note": "Disposable diagnostic updates on a repeated longest training patch; metrics do not measure model quality. No weights saved.",
    }
    output = PROJECT / "results" / "environment_check"
    output.mkdir(parents=True, exist_ok=True)
    report_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    report_path = output / f"utae_s2_batch{args.batch_size}_steps{args.steps}_{report_stamp}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PASS. Peak allocated: {report['peak_allocated_GiB']:.2f} GiB; reserved: {report['peak_reserved_GiB']:.2f} GiB", flush=True)
    print(f"Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
