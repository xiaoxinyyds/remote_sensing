"""Measure full B1 forward/backward/Adam memory before starting formal training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

import torch
import torch.nn.functional as F

from oatf.data import build_dataloader, load_metadata
from oatf.models import LateFusion
from oatf.protocol import Protocol, canonical_sha256


def move_batch(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}


def full_shape_batch(metadata, protocol, *, seed=1):
    torch.manual_seed(seed)
    spec = protocol.config
    batch_size = spec["training"]["batch_size"]
    size = spec["data"]["spatial_size"]
    batch = {"label": torch.zeros((batch_size, size, size), dtype=torch.int64),
             "modality_present": torch.ones((batch_size, 3), dtype=torch.bool)}
    for modality in ("S2", "S1A", "S1D"):
        longest = max(metadata.records, key=lambda record: len(record.dates[modality]))
        days = list(longest.dates[modality])
        key = modality.lower()
        batch[key] = torch.randn(batch_size, len(days), spec["data"]["channels"][modality], size, size)
        batch[f"dates_{key}"] = torch.tensor([days] * batch_size, dtype=torch.int64)
        batch[f"mask_{key}"] = torch.ones((batch_size, len(days)), dtype=torch.bool)
    return batch


def run(config_path, data_root, fold, device_name, case, steps, output):
    config = json.loads(config_path.read_text(encoding="utf-8"))
    protocol = Protocol.from_file(PROJECT / config["protocol_path"])
    torch.set_num_threads(2)
    torch.manual_seed(config["training"]["seed"])
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Use a GPU PyTorch environment before preflight.")
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if steps < 1:
        raise ValueError("steps must be >=1")
    metadata = load_metadata(data_root, protocol.config["data"]["reference_date"])
    if metadata.sha256 != protocol.metadata_sha256:
        raise ValueError("Server metadata differs from the packaged protocol")
    norm_dir = PROJECT / config["normalization_dir"]
    # Checking the public dataset path also validates normalization identity and
    # confirms the actual server data can be loaded, even for a synthetic stress case.
    loader = build_dataloader(data_root, fold, "train", norm_dir, protocol=protocol, num_workers=0)
    if case == "real":
        batch = next(iter(loader))
    else:
        sample = loader.dataset[0]
        del sample
        batch = full_shape_batch(metadata, protocol, seed=config["training"]["seed"])
    report = {"status": "running", "case": case, "experiment_fold": fold,
              "protocol_fingerprint": protocol.fingerprint, "config_fingerprint": canonical_sha256(config),
              "batch_size": protocol.config["training"]["batch_size"], "device": str(device),
              "shapes": {key: list(batch[key].shape) for key in ("s2", "s1a", "s1d")},
              "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
              "scope": "Isolated random-weight full forward/backward/Adam step; not a reported training experiment"}
    if device.type == "cuda":
        torch.cuda.set_device(device)
        # Match the formal trainer's convolution policy when measuring memory.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        free, total = torch.cuda.mem_get_info(device)
        report.update(gpu=torch.cuda.get_device_name(device), free_before_gib=free / 2**30, total_gib=total / 2**30)
        torch.cuda.reset_peak_memory_stats(device)
    amp_enabled = bool(config["training"]["amp"] and device.type == "cuda")
    report["model_source_fingerprint"] = canonical_sha256({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((PROJECT / "src/oatf/models").glob("*.py"))})
    t0 = time.monotonic()
    losses = []
    try:
        model = LateFusion(config["model"]).to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["lr"])
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        batch = move_batch(batch, device)
        successful_steps, skipped_amp_steps = 0, 0
        for _ in range(steps + 8):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(batch)["logits"]
                loss = F.cross_entropy(logits.float(), batch["label"], ignore_index=-100)
            if logits.shape != (report["batch_size"], 19, *batch["label"].shape[-2:]) or not torch.isfinite(loss):
                raise RuntimeError("Incorrect output shape or nonfinite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
            if not finite and not amp_enabled:
                raise RuntimeError("Nonfinite gradient during FP32 preflight")
            scaler.step(optimizer)
            scaler.update()
            if not finite:
                skipped_amp_steps += 1
                continue  # GradScaler reduced its scale and skipped the update.
            successful_steps += 1
            losses.append(float(loss.detach()))
            if successful_steps == steps:
                break
        if successful_steps != steps:
            raise RuntimeError("No stable AMP gradient scale within eight warmup retries")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            report["peak_allocated_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            report["peak_reserved_gib"] = torch.cuda.max_memory_reserved(device) / 2**30
        report.update(status="passed", amp=amp_enabled, steps=steps, skipped_amp_steps=skipped_amp_steps, losses=losses,
                      elapsed_seconds=round(time.monotonic() - t0, 3),
                      parameters=sum(p.numel() for p in model.parameters()))
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc),
                      guidance="Keep batch4 and full dates unchanged. Inspect free VRAM, close only your own conflicting jobs, and review checkpoint/frame chunk settings before modifying scientific conditions.")
        raise
    finally:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/b1_late_fusion.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--case", choices=("real", "worst_shape"), default="worst_shape")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--output", type=Path, default=PROJECT / "outputs/b1_preflight/worst_shape.json")
    args = parser.parse_args()
    run(args.config, args.data_root, args.fold, args.device, args.case, args.steps, args.output)


if __name__ == "__main__":
    main()
