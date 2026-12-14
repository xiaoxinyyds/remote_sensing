"""Budgeted CUDA B4/full-date capacity and short-batch throughput benchmark.

Run every case in a separate Python process. This is neither a complete epoch
nor an accuracy experiment, and a budget OOM is not proof of absolute hardware
incapability. No checkpoint or model weights are saved.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
MIB = 2**20
GIB = 2**30


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=("local", "full"), default="local")
    parser.add_argument("--variant", choices=("b2", "m1"), default="b2")
    parser.add_argument("--crop-size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--batches", type=int, default=3, help="Real B4 batches: first finite update warms up; remaining batches are measured")
    parser.add_argument("--worst-shape", action="store_true", help="One capacity update at the per-modality global maximum T from metadata")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def _path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


def _nvidia_memory(device_index, properties):
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=False,
    )
    if result.returncode:
        raise RuntimeError("nvidia-smi memory query did not succeed")
    entries = []
    for row in csv.reader(result.stdout.splitlines()):
        if len(row) != 5:
            continue
        index, uuid, name, total, free = (item.strip() for item in row)
        try:
            entries.append({"physical_index": int(index), "uuid": uuid, "name": name,
                            "total_bytes": int(float(total) * MIB), "free_bytes": int(float(free) * MIB)})
        except ValueError:
            continue
    if not entries:
        raise RuntimeError("nvidia-smi did not provide numeric dedicated memory values")
    uuid = str(getattr(properties, "uuid", ""))
    matching = [entry for entry in entries if uuid and entry["uuid"] == uuid]
    if len(matching) == 1:
        return matching[0]
    if len(entries) == 1:
        return entries[0]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        matching = [entry for entry in entries if entry["physical_index"] == device_index]
    else:
        identities = [value.strip() for value in visible.split(",")]
        if device_index >= len(identities):
            raise RuntimeError("Cannot map CUDA device to nvidia-smi dedicated memory")
        identity = identities[device_index]
        matching = [entry for entry in entries if (identity.isdigit() and entry["physical_index"] == int(identity))
                    or (identity.startswith("GPU-") and entry["uuid"].startswith(identity))]
    if len(matching) != 1:
        raise RuntimeError("Cannot safely map CUDA logical device to nvidia-smi physical device")
    return matching[0]


def compute_budget(cuda_free, cuda_total, property_total, nvidia_free, nvidia_total):
    """Pure arithmetic for independently reviewable conservative allocator limits."""
    total = min(int(cuda_total), int(property_total), int(nvidia_total))
    reserve = 512 * MIB
    budget = min(int(0.8 * total), int(cuda_free) - reserve, int(nvidia_free) - reserve)
    return {
        "budget_bytes": max(0, budget), "budget_mib": max(0, budget) / MIB,
        "allocator_fraction": max(0, budget) / int(property_total),
        "desktop_reserve_mib": 512, "maximum_total_fraction": 0.8,
        "formula": "min(0.8*min(reported_totals),cuda_free-512MiB,nvidia_free-512MiB)",
        "minimum_required_budget_mib": 1024,
    }


def _atomic_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _record_memory(report, torch, device):
    try:
        report["peak_allocated_mib"] = max(report.get("peak_allocated_mib", 0), torch.cuda.max_memory_allocated(device) / MIB)
        report["peak_reserved_mib"] = max(report.get("peak_reserved_mib", 0), torch.cuda.max_memory_reserved(device) / MIB)
        report["allocated_mib_at_last_sample"] = torch.cuda.memory_allocated(device) / MIB
        report["reserved_mib_at_last_sample"] = torch.cuda.memory_reserved(device) / MIB
    except Exception:
        pass


def _worst_shape_batch(metadata, protocol, crop_size, torch):
    generator = torch.Generator().manual_seed(1)
    batch = {"label": torch.randint(0, 19, (4, crop_size, crop_size), generator=generator),
             "modality_present": torch.ones((4, 3), dtype=torch.bool),
             "patch_id": -torch.arange(1, 5, dtype=torch.int64)}
    reference_ids = {}
    for modality, channels in protocol.config["data"]["channels"].items():
        record = max(metadata.records, key=lambda item: len(item.dates[modality]))
        key, days = modality.lower(), list(record.dates[modality])
        count = len(days)
        batch[key] = torch.randn(4, count, channels, crop_size, crop_size, generator=generator)
        batch[f"dates_{key}"] = torch.tensor([days] * 4, dtype=torch.int64)
        batch[f"mask_{key}"] = torch.ones((4, count), dtype=torch.bool)
        batch[f"lengths_{key}"] = torch.full((4,), count, dtype=torch.int64)
        batch[f"key_padding_mask_{key}"] = ~batch[f"mask_{key}"]
        reference_ids[modality] = record.patch_id
    return batch, reference_ids


def run_benchmark(args):
    if args.batches < 1 or (not args.worst_shape and args.batches < 2):
        raise ValueError("Real mode requires at least two batches (one warmup); worst-shape requires a positive batch argument")
    began = time.perf_counter()
    suffix = "local" if args.preset == "local" else "full_candidate"
    config_path = PROJECT / "configs" / f"{args.variant}_{suffix}.json"
    report = {
        "status": "initializing", "scope": "short_batch_capacity_and_throughput_not_complete_epoch_or_accuracy",
        "formal_result": False, "preset": args.preset, "variant": args.variant,
        "case": "synthetic_global_maximum_shape" if args.worst_shape else "distinct_real_training_batches",
        "crop_size": args.crop_size, "batch_size": 4, "requested_real_batches": args.batches,
        "experiment_fold": args.fold, "temporal_sampling": "all_original_observations",
        "seed": 1, "process_id": os.getpid(), "config_path": str(config_path),
        "started_at_utc": datetime.now(timezone.utc).isoformat(), "batches": [],
        "timing_notes": ["First successful real-batch update is warmup and excluded from measured summaries",
                         "GPU-synchronized wall-clock optimizer timing includes finite-gradient diagnostics and AMP retries",
                         "No checkpoint IO; data waiting and host-to-device transfer are recorded separately",
                         "Each CLI case must run in its own independent process"],
        "limitations": ["Budget exceeded means failure under the current desktop-safe allocator budget, not absolute hardware incapability",
                        "Allocator fraction does not cover every driver allocation; a separate 512MiB desktop margin is retained",
                        "A few training batches do not measure a full epoch, validation cost, accuracy or multi-GPU scaling"],
    }
    torch, device = None, None
    try:
        sys.path.insert(0, str(PROJECT / "src"))
        import numpy as np
        import torch as torch_module
        torch = torch_module
        from oatf.data import build_dataloader, load_metadata
        from oatf.models import CrossModalSegmenter
        from oatf.protocol import Protocol, canonical_sha256
        from oatf.training.engine import move_to_device
        from oatf.training.prototype_runner import assert_local_imports, center_crop, optimization_attempt

        assert_local_imports()
        device = torch.device(args.device)
        if device.type != "cuda":
            report.update(status="unsupported_device", message="This capacity benchmark requires an explicit CUDA device; there is no CPU fallback")
            return report
        if not torch.cuda.is_available():
            report.update(status="cuda_unavailable")
            return report
        torch.cuda.set_device(device)
        device = torch.device("cuda", torch.cuda.current_device())
        properties = torch.cuda.get_device_properties(device)
        cuda_free, cuda_total = torch.cuda.mem_get_info(device)
        report.update(device=str(device), gpu=properties.name, torch=torch.__version__, cuda_runtime=torch.version.cuda,
                      cuda_free_before_mib=cuda_free / MIB, cuda_total_mib=cuda_total / MIB,
                      property_total_mib=properties.total_memory / MIB)
        try:
            physical = _nvidia_memory(device.index, properties)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            report.update(status="headroom_unverified", message="Dedicated GPU free memory could not be safely verified with nvidia-smi; no model was allocated")
            return report
        report["nvidia_smi_before"] = physical
        budget = compute_budget(cuda_free, cuda_total, properties.total_memory, physical["free_bytes"], physical["total_bytes"])
        report["memory_budget"] = budget
        if budget["budget_bytes"] < GIB:
            report.update(status="insufficient_headroom", message="Current safe allocator budget is below 1GiB; no model was allocated")
            return report
        torch.cuda.set_per_process_memory_fraction(budget["allocator_fraction"], device)
        torch.cuda.reset_peak_memory_stats(device)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["model"]["variant"] != args.variant or config["training"]["batch_size"] != 4:
            raise ValueError("Benchmark configuration must match the requested paired B4 variant")
        report.update(config=config, config_fingerprint=canonical_sha256(config), stage="data_setup")
        data_root = args.data_root or Path(config["data"]["dataset_root"])
        protocol = Protocol.from_file(_path(config["data"]["protocol_path"]))
        metadata = load_metadata(data_root, protocol.config["data"]["reference_date"])
        if metadata.sha256 != protocol.metadata_sha256:
            raise ValueError("Dataset metadata does not match the fixed protocol")
        report.update(dataset_root=str(data_root.resolve()), metadata_sha256=metadata.sha256,
                      protocol_fingerprint=protocol.fingerprint, metadata_patch_count=len(metadata.records),
                      source_fingerprint=canonical_sha256({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                                         for p in sorted((PROJECT / "src/oatf/models").glob("*.py"))}))
        torch.set_num_threads(2)
        random.seed(1)
        np.random.seed(1)
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        loader, iterator = None, None
        if not args.worst_shape:
            normalization_dir = _path(config["data"]["normalization_dir"])
            loader = build_dataloader(data_root, args.fold, "train", normalization_dir, protocol=protocol, num_workers=0)
            if loader.batch_size != 4 or args.batches > len(loader.dataset) // 4:
                raise ValueError("Requested benchmark must use distinct complete real B4 batches")
            loader.generator.manual_seed(1)
            iterator = iter(loader)
            report.update(training_patch_count=len(loader.dataset),
                          normalization_sha256=hashlib.sha256((normalization_dir / f"fold_{args.fold}.json").read_bytes()).hexdigest())
        report["stage"] = "model_allocation"
        model = CrossModalSegmenter(config["model"]).to(device).train()
        report["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        report["trainable_parameter_count"] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        training = config["training"]
        optimizer = torch.optim.Adam((parameter for parameter in model.parameters() if parameter.requires_grad),
                                     lr=training["lr"], betas=tuple(training["betas"]), eps=training["epsilon"], weight_decay=training["weight_decay"])
        amp = bool(training["amp"])
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        report.update(amp=amp, optimizer="Adam", stage="batch_preparation")
        _record_memory(report, torch, device)
        seen_ids = set()
        for batch_index in range(1 if args.worst_shape else args.batches):
            torch.cuda.synchronize(device)
            wall_started = time.perf_counter()
            data_started = time.perf_counter()
            if args.worst_shape:
                source, reference_ids = _worst_shape_batch(metadata, protocol, args.crop_size, torch)
                report["worst_shape_reference_patch_ids"] = reference_ids
                crop_box = [0, 0, args.crop_size, args.crop_size]
                data_seconds = 0.0
                preparation_seconds = time.perf_counter() - data_started
            else:
                source = next(iterator)
                data_seconds = time.perf_counter() - data_started
                crop_started = time.perf_counter()
                source, crop_box = center_crop(source, args.crop_size)
                preparation_seconds = time.perf_counter() - crop_started
                ids = source["patch_id"].tolist()
                if seen_ids.intersection(ids):
                    raise ValueError("Real benchmark unexpectedly repeated a training patch")
                seen_ids.update(ids)
            record = {
                "batch_index": batch_index, "warmup": not args.worst_shape and batch_index == 0,
                "patch_ids": source["patch_id"].tolist(), "crop_box": crop_box,
                "sequence_lengths": {key: source[f"lengths_{key}"].tolist() for key in ("s2", "s1a", "s1d")},
                "shapes": {key: list(source[key].shape) for key in ("s2", "s1a", "s1d")},
                "data_wait_seconds": data_seconds, "cpu_preparation_seconds": preparation_seconds, "attempts": [],
            }
            report["batches"].append(record)
            report.update(stage="host_to_device", current_batch_index=batch_index)
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
            transfer_started = time.perf_counter()
            batch = move_to_device(source, device)
            torch.cuda.synchronize(device)
            record["host_to_device_seconds"] = time.perf_counter() - transfer_started
            report["stage"] = "optimization"
            update_started = time.perf_counter()
            for attempt_index in range(12):
                torch.cuda.synchronize(device)
                attempt_started = time.perf_counter()
                attempt = optimization_attempt(model, batch, optimizer, scaler, device=device, amp=amp)
                torch.cuda.synchronize(device)
                attempt["gpu_synchronized_wall_seconds"] = time.perf_counter() - attempt_started
                attempt["attempt_index"] = attempt_index
                record["attempts"].append(attempt)
                if attempt["updated"]:
                    break
            else:
                report.update(status="amp_scale_unstable", message="No finite optimizer update within 12 bounded AMP attempts")
                return report
            record.update(optimization_seconds=time.perf_counter() - update_started,
                          total_batch_wall_seconds=time.perf_counter() - wall_started,
                          successful_updates=1, gradients_finite=True,
                          peak_allocated_mib=torch.cuda.max_memory_allocated(device) / MIB,
                          peak_reserved_mib=torch.cuda.max_memory_reserved(device) / MIB)
            _record_memory(report, torch, device)
            del batch, source
            optimizer.zero_grad(set_to_none=True)
        measured = [] if args.worst_shape else [record for record in report["batches"] if not record["warmup"]]
        report["measured_batch_count"] = len(measured)
        if measured:
            report["measured_summary"] = {
                "mean_optimization_seconds": statistics.mean(record["optimization_seconds"] for record in measured),
                "min_optimization_seconds": min(record["optimization_seconds"] for record in measured),
                "max_optimization_seconds": max(record["optimization_seconds"] for record in measured),
                "mean_data_wait_seconds": statistics.mean(record["data_wait_seconds"] for record in measured),
                "mean_host_to_device_seconds": statistics.mean(record["host_to_device_seconds"] for record in measured),
                "mean_total_batch_wall_seconds": statistics.mean(record["total_batch_wall_seconds"] for record in measured),
                "patches_per_second_optimization_only": 4 / statistics.mean(record["optimization_seconds"] for record in measured),
            }
            report["rough_epoch_projection_excluding_validation_checkpoint"] = {
                "training_batches": math.ceil(len(loader.dataset) / 4),
                "seconds": statistics.mean(record["total_batch_wall_seconds"] for record in measured) * math.ceil(len(loader.dataset) / 4),
                "scope": "small_sample_projection_not_a_measured_epoch_not_transferable_to_a_rental_GPU",
            }
        report.update(status="passed", stage="complete", successful_updates=len(report["batches"]))
        return report
    except Exception as exc:
        oom = torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError)
        oom = oom or "out of memory" in str(exc).lower()
        report.update(status="budget_exceeded" if oom else "error", error_type=type(exc).__name__, message=str(exc)[:2500])
        if oom:
            report["interpretation"] = "Current desktop-safe allocator budget was exceeded; this does not prove absolute hardware incapability"
        return report
    finally:
        if torch is not None and device is not None and device.type == "cuda":
            _record_memory(report, torch, device)
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds_process=time.perf_counter() - began)
        _atomic_report(args.output, report)
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def main(argv=None):
    args = build_parser().parse_args(argv)
    result = run_benchmark(args)
    return 0 if result["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
