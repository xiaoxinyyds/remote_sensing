"""Formal paired B2/M1 training CLI. Test evaluation is an explicit separate action."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import sys
import time
import traceback

import numpy as np
import torch

from oatf.data import build_dataloader
from oatf.protocol import Protocol, canonical_sha256
from .checkpoint import RunLock, atomic_json, atomic_torch_save, capture_rng_state, load_checkpoint, restore_rng_state
from .engine import run_epoch

PROJECT = Path(__file__).resolve().parents[3]


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs" / "b2_full_candidate.json")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--test-after-training", action="store_true")
    parser.add_argument("--epochs", type=int, help="Budget override for a separately labelled smoke run")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--max-test-batches", type=int)
    parser.add_argument("--progress-seconds", type=float, default=5.0)
    return parser


def _project_path(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT / path


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _implementation_fingerprint():
    root = PROJECT / "src" / "oatf"
    entries = {path.relative_to(root).as_posix(): _sha256(path) for path in sorted(root.rglob("*.py"))}
    return canonical_sha256(entries)


def _serial_epoch(result):
    return {key: value for key, value in result.items() if key != "confusion_matrix"}


def _save_prediction(path, example):
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, patch_id=np.int64(example["patch_id"] if example["patch_id"] is not None else -1), prediction=example["prediction"].numpy(),
                            ground_truth=example["ground_truth"].numpy(),
                            valid_mask=(example["ground_truth"] != -100).numpy())
    os.replace(temporary, path)


def resolve_checkpoint(value, run_dir):
    if value in ("auto", "last", "best"):
        return Path(run_dir) / ("best.pt" if value == "best" else "last.pt")
    return Path(value).expanduser().resolve()


def _checkpoint_path(value, run_dir):
    return resolve_checkpoint(value, run_dir)


def is_strict_improvement(score, best):
    """Validation ties keep the earlier epoch; NaN can never become best."""
    return (score is not None and isinstance(score, (int, float)) and not isinstance(score, bool)
            and math.isfinite(score) and (best is None or score > best))


def validate_run_identity(saved, current, *, evaluation=False):
    _validate_identity(saved, current, evaluation=evaluation)


def _validate_formal_config(config, protocol):
    """Validate the shipped/native-128 B2-M1 contract and return training settings."""
    data = config["data"]
    training = config["training"]
    contract = protocol.config["training"]
    for key, expected in (("batch_size", contract["batch_size"]), ("epochs", contract["epochs"]),
                          ("lr", contract["learning_rate"]), ("seed", contract["seed"])):
        if training[key] != expected:
            raise ValueError(f"B2/M1 config training.{key} does not match the frozen protocol")
    if training.get("optimizer") != contract["optimizer"] or training.get("scheduler") != contract["scheduler"]:
        raise ValueError("B2/M1 optimizer/scheduler must match the frozen protocol")
    if list(training.get("betas", [])) != list(contract["betas"]):
        raise ValueError("B2/M1 Adam betas must match the frozen protocol")
    if training.get("epsilon") != contract["epsilon"] or training.get("weight_decay") != contract["weight_decay"]:
        raise ValueError("B2/M1 Adam epsilon/weight_decay must match the frozen protocol")
    if training.get("gradient_accumulation_steps") != contract["gradient_accumulation_steps"]:
        raise ValueError("B2/M1 gradient accumulation must match the frozen protocol")
    if not isinstance(training["amp"], bool) or training["amp"] is not True:
        raise ValueError("This protocol requires the same configured AMP policy for B2/M1")
    expected_size = protocol.config["data"]["spatial_size"]
    if isinstance(expected_size, int):
        expected_pair = [expected_size, expected_size]
    else:
        expected_pair = list(expected_size)
    actual_size = data.get("spatial_size")
    actual_pair = [actual_size, actual_size] if isinstance(actual_size, int) else list(actual_size or [])
    expected_data = {
        "spatial_size": expected_pair,
        "crop_size": expected_size,
        "crop_mode": "none_full_native_patch",
        "temporal_sampling": "all_original_observations",
    }
    if actual_pair != expected_pair:
        raise ValueError("B2/M1 config data.spatial_size does not match the full native-128 protocol")
    for key in ("crop_size", "crop_mode", "temporal_sampling"):
        if data.get(key) != expected_data[key]:
            raise ValueError(f"B2/M1 config data.{key} does not match the full native-128 protocol")
    return training


def _validate_identity(saved, current, *, evaluation=False):
    if evaluation:
        keys = ("model", "candidate_id", "variant", "experiment", "protocol_fingerprint", "metadata_sha256", "normalization_sha256", "experiment_fold", "split_ids_sha256")
        differences = [key for key in keys if saved.get(key) != current.get(key)]
    else:
        differences = [key for key in set(saved) | set(current) if saved.get(key) != current.get(key)]
    if differences:
        raise ValueError("Checkpoint scientific/data identity mismatch: " + ", ".join(sorted(differences)))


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


def run_training(args, *, model_factory=None, loader_factory=None, stop_requested=None):
    """Run one fold. Factories can be injected for independent small-data tests.

    run_dir is used literally (no implicit Fold_N suffix). Checkpoints are
    last.pt / best.pt and record the last fully completed training+val epoch.
    """
    for name in ("epochs", "max_train_batches", "max_val_batches", "max_test_batches"):
        value = getattr(args, name, None)
        if value is not None and value < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be a positive integer")
    if args.progress_seconds <= 0:
        raise ValueError("--progress-seconds must be positive")
    if args.evaluate_only and args.resume is not None:
        raise ValueError("Use --checkpoint for evaluation, not --resume")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    data_config = config["data"]
    protocol_path = _project_path(data_config["protocol_path"])
    protocol = Protocol.from_file(protocol_path)
    normalizations = _project_path(data_config["normalization_dir"])
    normalization_path = normalizations / f"fold_{args.fold}.json"
    if not normalization_path.is_file():
        raise FileNotFoundError(f"Missing training-fold normalization: {normalization_path}")
    training = _validate_formal_config(config, protocol)
    contract = protocol.config["training"]
    epochs = args.epochs if args.epochs is not None else training["epochs"]
    smoke = bool(args.max_train_batches is not None or args.max_val_batches is not None
                 or args.max_test_batches is not None or epochs != contract["epochs"])
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only cpu or cuda devices are supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. A CPU smoke run requires explicit --device cpu")
    effective_amp = training["amp"] and device.type == "cuda"
    workers = args.num_workers if args.num_workers is not None else training["num_workers"]
    if workers < 0:
        raise ValueError("num_workers cannot be negative")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    reporter = RunReporter(args.run_dir, interval=args.progress_seconds, epochs=epochs, device=device)
    stop = {"requested": False, "signal": None}
    old_handlers = {}

    def request_stop(signum, frame):
        del frame
        stop["requested"] = True
        stop["signal"] = signum

    def should_stop():
        return bool(stop["requested"] or (stop_requested is not None and stop_requested()))

    with RunLock(args.run_dir):
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                old_handlers[signum] = signal.getsignal(signum)
                signal.signal(signum, request_stop)
            seed = training["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark = False
                torch.backends.cudnn.deterministic = True
            factory = loader_factory or build_dataloader
            loaders = {}
            required_splits = ("test",) if args.evaluate_only else ("train", "val")
            for split in required_splits:
                loaders[split] = factory(args.data_root, args.fold, split, normalizations, protocol=protocol, num_workers=workers)
            # Source identity includes all three exact ID lists, even when test
            # has not been iterated or its images read during training.
            source = next(iter(loaders.values())).dataset
            metadata = source.metadata
            ids = {split: metadata.ids_for_folds(protocol.folds_for(args.fold, split)) for split in ("train", "val", "test")}
            variant = str(config["model"].get("variant", "")).lower()
            if variant not in ("b2", "m1"):
                raise ValueError("B2/M1 config model.variant must be b2 or m1")
            variant_label = "B2" if variant == "b2" else "M1"
            data_identity = {key: data_config[key] for key in ("protocol_path", "normalization_dir", "crop_size", "crop_mode", "temporal_sampling")}
            spatial = data_config["spatial_size"]
            data_identity["spatial_size"] = [spatial, spatial] if isinstance(spatial, int) else list(spatial)
            candidate_id = "B2-cross-modal" if variant == "b2" else "M1-CT-Align"
            identity = {
                "baseline": candidate_id, "candidate_id": candidate_id,
                "variant": variant_label, "experiment": variant_label, "model": config["model"],
                "training": {key: value for key, value in training.items() if key != "num_workers"},
                "data": data_identity,
                "effective_epochs": epochs, "effective_amp": bool(effective_amp),
                "max_train_batches": args.max_train_batches, "max_val_batches": args.max_val_batches,
                "max_test_batches": args.max_test_batches,
                "smoke_run": smoke, "fold": args.fold, "experiment_fold": args.fold,
                "protocol_fingerprint": protocol.fingerprint, "metadata_sha256": metadata.sha256,
                "normalization_sha256": _sha256(normalization_path),
                "split_ids_sha256": {split: canonical_sha256(values) for split, values in ids.items()},
                "implementation_fingerprint": _implementation_fingerprint(),
            }
            resolved = {
                "config": config, "run_identity": identity, "data_root": str(args.data_root.resolve()),
                "normalization_path": str(normalization_path.resolve()), "protocol_path": str(protocol_path.resolve()),
                "device": str(device), "effective_amp": bool(effective_amp), "num_workers": workers,
                "smoke_run": smoke, "effective_epochs": epochs,
                "environment": {"python": sys.version, "platform": platform.platform(), "torch": torch.__version__, "numpy": np.__version__},
            }
            run_config_path = args.run_dir / "run_config.json"
            new_run = not run_config_path.exists()
            if run_config_path.exists() and not args.evaluate_only:
                existing = json.loads(run_config_path.read_text(encoding="utf-8"))
                _validate_identity(existing["run_identity"], identity)
                if args.resume is None:
                    raise ValueError("Run directory already has an experiment; pass --resume auto or choose a new run-dir")
            if not args.evaluate_only and not run_config_path.exists():
                atomic_json(run_config_path, resolved)
                atomic_json(args.run_dir / "split_patch_ids.json", ids)
                atomic_json(args.run_dir / "normalization.json", json.loads(normalization_path.read_text(encoding="utf-8")))
            if model_factory is None:
                from oatf.models import CrossModalSegmenter
                model_factory = CrossModalSegmenter
            model = model_factory(config["model"]).to(device)
            resolved["resolved_model_config"] = getattr(model, "config", config["model"])
            if device.type == "cuda":
                resolved["environment"]["cuda_device"] = torch.cuda.get_device_name(device)
            if new_run and not args.evaluate_only:
                atomic_json(run_config_path, resolved)
            reporter.log(f"{identity['baseline']} fold={args.fold} device={device} AMP={effective_amp} batch={training['batch_size']} "
                         f"epochs={epochs} smoke_run={smoke} parameters={sum(p.numel() for p in model.parameters())}")
            if args.evaluate_only:
                return _evaluate(args, model, loaders["test"], device, effective_amp, identity, reporter, resolved,
                                 stop_requested=lambda: stop["requested"])
            optimizer = torch.optim.Adam(model.parameters(), lr=training["lr"], betas=tuple(contract["betas"]),
                                         eps=contract["epsilon"], weight_decay=contract["weight_decay"])
            scaler = torch.amp.GradScaler("cuda", enabled=effective_amp)
            start_epoch, global_step = 0, 0
            best_val, best_epoch, history = None, None, []
            if args.resume is not None:
                checkpoint_path = _checkpoint_path(args.resume, args.run_dir)
                if checkpoint_path.exists():
                    checkpoint = load_checkpoint(checkpoint_path, device=device)
                    _validate_identity(checkpoint["run_identity"], identity)
                    model.load_state_dict(checkpoint["model_state"])
                    optimizer.load_state_dict(checkpoint["optimizer_state"])
                    scaler.load_state_dict(checkpoint["scaler_state"])
                    start_epoch, global_step = checkpoint["epoch"], checkpoint["global_step"]
                    best_val, best_epoch, history = checkpoint["best_val_miou"], checkpoint["best_epoch"], checkpoint["history"]
                    restore_rng_state(checkpoint["rng_state"], loaders, device)
                    reporter.context.update(epoch=start_epoch, best_val_miou=best_val, best_epoch=best_epoch)
                    reporter.log(f"Resumed {checkpoint_path}; replay starts at epoch {start_epoch + 1}")
                elif args.resume == "auto":
                    reporter.log("No last.pt yet; starting the first epoch")
                else:
                    raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
            for epoch in range(start_epoch + 1, epochs + 1):
                if should_stop():
                    break
                dataset = loaders["train"].dataset
                if hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(epoch - 1)
                reporter.context.update(epoch=epoch, best_val_miou=best_val, best_epoch=best_epoch)
                epoch_started = time.monotonic()
                train = run_epoch(model, loaders["train"], device=device, optimizer=optimizer, scaler=scaler,
                                  amp=effective_amp, max_batches=args.max_train_batches,
                                  progress_callback=lambda details: reporter.write("train", details),
                                  stop_requested=should_stop)
                if train["interrupted"]:
                    break
                if args.max_train_batches is None and train["sample_count"] != len(loaders["train"].dataset):
                    raise ValueError("Training loader did not cover every training patch")
                val = run_epoch(model, loaders["val"], device=device, amp=effective_amp,
                                max_batches=args.max_val_batches,
                                progress_callback=lambda details: reporter.write("val", details),
                                stop_requested=should_stop,
                                prediction_callback=lambda example: _save_prediction(args.run_dir / "val_prediction_last.npz", example))
                if val["interrupted"]:
                    break
                if args.max_val_batches is None and val["sample_count"] != len(loaders["val"].dataset):
                    raise ValueError("Validation loader did not cover every validation patch")
                score = val["metrics"]["mIoU"]
                if score is None:
                    raise ValueError("Validation has no valid semantic pixels, so a best checkpoint cannot be selected")
                global_step += train["optimizer_steps"]
                improved = is_strict_improvement(score, best_val)
                if improved:
                    best_val, best_epoch = score, epoch
                epoch_record = {"epoch": epoch, "train": _serial_epoch(train), "val": _serial_epoch(val),
                                "best_val_miou": best_val, "best_epoch": best_epoch,
                                "elapsed_seconds": time.monotonic() - epoch_started, "smoke_run": smoke}
                history.append(epoch_record)
                atomic_json(args.run_dir / "history.json", history)
                checkpoint = {
                    "checkpoint_version": 1, "epoch": epoch, "global_step": global_step,
                    "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(), "best_val_miou": best_val, "best_epoch": best_epoch,
                    "history": history, "run_identity": identity, "resolved_config": resolved,
                    "rng_state": capture_rng_state(loaders, device),
                }
                if improved:
                    atomic_torch_save(args.run_dir / "best.pt", checkpoint)
                atomic_torch_save(args.run_dir / "last.pt", checkpoint)
                atomic_json(args.run_dir / "val_confusion_matrix_last.json", val["confusion_matrix"].tolist())
                if improved:
                    atomic_json(args.run_dir / "val_confusion_matrix_best.json", val["confusion_matrix"].tolist())
                    sample_path = args.run_dir / "val_prediction_best.npz"
                    sample_temp = sample_path.with_name(sample_path.name + f".tmp-{os.getpid()}")
                    sample_temp.write_bytes((args.run_dir / "val_prediction_last.npz").read_bytes())
                    os.replace(sample_temp, sample_path)
                reporter.context.update(best_val_miou=best_val, best_epoch=best_epoch)
                reporter.event({"phase": "epoch_complete", **epoch_record})
                reporter.write("epoch_complete", {"epoch_seconds": time.monotonic() - epoch_started,
                                                   "eta_training_seconds": (time.monotonic() - epoch_started) * (epochs - epoch)}, force=True)
                reporter.log(f"epoch={epoch} train_loss={train['loss']} val_mIoU={score:.6f}% "
                             f"best={best_val:.6f}%@{best_epoch} checkpoint=last.pt")
            if stop["requested"] or (stop_requested is not None and stop_requested()):
                message = "Stopped after the current batch. Resume replays the incomplete epoch from last.pt; no partial epoch is certified."
                reporter.write("stopped", {"signal": stop["signal"], "message": message}, force=True, status="stopped")
                reporter.log(message)
                return {"status": "stopped", "best_val_miou": best_val, "best_epoch": best_epoch}
            reporter.write("complete", {"best_val_miou": best_val, "best_epoch": best_epoch}, force=True, status="complete")
            reporter.log("Training complete. Test evaluation remains explicit unless --test-after-training was selected.")
            if args.test_after_training:
                test_loader = factory(args.data_root, args.fold, "test", normalizations, protocol=protocol, num_workers=workers)
                args.checkpoint = "best"
                return _evaluate(args, model, test_loader, device, effective_amp, identity, reporter, resolved,
                                 stop_requested=should_stop)
            return {"status": "complete", "best_val_miou": best_val, "best_epoch": best_epoch}
        except Exception as exc:
            oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            diagnosis = ("CUDA OOM. Scientific parameters were not changed automatically; last.pt remains the last complete epoch. "
                         "Inspect other GPU users and the memory preflight before restarting.") if oom else str(exc)
            reporter.write("error", {"error_type": type(exc).__name__, "message": diagnosis}, force=True,
                           status="oom" if oom else "error")
            reporter.log(diagnosis + "\n" + traceback.format_exc())
            raise
        finally:
            for signum, handler in old_handlers.items():
                signal.signal(signum, handler)


def _evaluate(args, model, loader, device, amp, identity, reporter, resolved, stop_requested=None):
    checkpoint_path = _checkpoint_path(args.checkpoint, args.run_dir)
    checkpoint = load_checkpoint(checkpoint_path, device=device)
    _validate_identity(checkpoint["run_identity"], identity, evaluation=True)
    model.load_state_dict(checkpoint["model_state"])
    reporter.context.update(epoch=checkpoint["epoch"], best_val_miou=checkpoint["best_val_miou"], best_epoch=checkpoint["best_epoch"])
    result = run_epoch(model, loader, device=device, amp=amp, max_batches=args.max_test_batches,
                       progress_callback=lambda details: reporter.write("test", details), stop_requested=stop_requested,
                       prediction_callback=lambda example: _save_prediction(args.run_dir / "test_prediction.npz", example))
    if result["interrupted"]:
        reporter.write("test_stopped", {"message": "Incomplete test evaluation was not published; restart evaluation from the beginning."},
                       force=True, status="stopped")
        return {"status": "stopped", "phase": "test"}
    report = {
        "phase": "test", "checkpoint": str(checkpoint_path.resolve()), "checkpoint_sha256": _sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint["epoch"], "trained_run_identity": checkpoint["run_identity"],
        "sample_count": result["sample_count"], "expected_sample_count": len(loader.dataset),
        "test_ids": result["patch_ids"], "expected_test_ids": list(loader.dataset.patch_ids),
        "loss": result["loss"], "metrics": result["metrics"], "confusion_matrix": result["confusion_matrix"].tolist(),
        "prediction_example": "test_prediction.npz", "max_test_batches": args.max_test_batches,
        "partial_dataset": result["partial_dataset"],
        "evaluation_device": str(device), "evaluation_amp": bool(amp),
    }
    if args.max_test_batches is None and report["sample_count"] != report["expected_sample_count"]:
        raise ValueError("Test evaluation did not cover every test patch")
    expected_ids = list(loader.dataset.patch_ids)
    evaluated_ids = result["patch_ids"]
    complete_coverage = (args.max_test_batches is None
                         and report["sample_count"] == report["expected_sample_count"]
                         and set(evaluated_ids) == set(expected_ids))
    missing = sorted(set(expected_ids) - set(evaluated_ids))
    sample_coverage = {
        "expected": len(expected_ids), "evaluated": len(evaluated_ids),
        "complete": complete_coverage, "missing": missing,
    }
    last_checkpoint = load_checkpoint(args.run_dir / "last.pt", device="cpu")
    last_epoch_completed = last_checkpoint.get("epoch") if isinstance(last_checkpoint, dict) else None
    formal_result = bool(not identity.get("smoke_run") and not args.max_test_batches and complete_coverage
                         and last_epoch_completed == args.epochs)
    atomic_json(args.run_dir / "test_results.json", report)
    atomic_json(args.run_dir / "test_confusion_matrix.json", report["confusion_matrix"])
    atomic_json(args.run_dir / "evaluation_config.json", resolved)
    reporter.event({key: value for key, value in report.items() if key != "confusion_matrix"})
    reporter.write("test_complete", {"test_mIoU": result["metrics"]["mIoU"], "sample_count": result["sample_count"]}, force=True, status="complete")
    reporter.log(f"Test complete: {result['sample_count']} patches; mIoU={result['metrics']['mIoU']}%")
    return {
        "status": "complete", **report,
        "best_epoch": checkpoint["best_epoch"],
        "sample_coverage": sample_coverage,
        "training_completion_verified": bool(last_epoch_completed == args.epochs and not result["interrupted"]),
        "formal_result": formal_result,
        "evaluate_only": True,
        "evaluation_scope": "full_test" if complete_coverage else "limited_test_smoke",
        "test_patch_ids_sha256": canonical_sha256(expected_ids),
        "evaluated_patch_ids_sha256": canonical_sha256(evaluated_ids),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_training(args)


if __name__ == "__main__":
    main()
