"""One reproducible PASTIS-R experiment fold, including fixed-scenario evaluation."""
from __future__ import annotations

import argparse
import copy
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

from oatf.protocol import canonical_sha256
from oatf.training.checkpoint import (RunLock, atomic_json, atomic_torch_save,
    capture_rng_state, restore_rng_state, load_checkpoint)
from oatf.training.formal_runner import RunReporter, _save_prediction
from .data import build_loader, MIXTURE_VERSION
from .engine import run_epoch
from .resumable import snapshot

PROJECT = Path(__file__).resolve().parents[3]
STANDARD_SCENARIOS = {"none", "random_keep_75", "random_keep_50", "random_keep_25",
    "block_drop_15d", "block_drop_30d", "block_drop_45d", "block_drop_60d",
    "random_matched_30d", "random_matched_45d", "optical_missing", "sar_missing"}
ORBIT_TEST_SCENARIOS = {"s1a_missing", "s1d_missing"}


def required_test_scenarios(config):
    return STANDARD_SCENARIOS | ORBIT_TEST_SCENARIOS if config["modules"].get("sar_mode") in {"shared", "orbit"} else STANDARD_SCENARIOS


def project_path(value):
    path = Path(value)
    return path if path.is_absolute() else PROJECT / path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def implementation_fingerprint():
    root = PROJECT / "src" / "oatf"
    return canonical_sha256({p.relative_to(root).as_posix(): sha256(p)
                             for p in sorted(root.rglob("*.py"))})


def runtime_signature():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for a formal capacity certificate")
    prop = torch.cuda.get_device_properties(0)
    return {"gpu_name": prop.name, "total_memory_bytes": prop.total_memory,
            "gpu_uuid": str(getattr(prop, "uuid", "unavailable")),
            "torch": torch.__version__, "cuda_runtime": torch.version.cuda}


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--resume", nargs="?", const="auto")
    p.add_argument("--evaluate-only", action="store_true")
    p.add_argument("--checkpoint", default="best")
    p.add_argument("--test-after-training", action="store_true")
    p.add_argument("--epochs", type=int, help="A budget override is always labelled smoke")
    p.add_argument("--max-train-batches", type=int)
    p.add_argument("--max-val-batches", type=int)
    p.add_argument("--max-test-batches", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--progress-seconds", type=float, default=30.0)
    p.add_argument("--step-save", type=int, default=20)
    p.add_argument("--keep-steps", type=int, default=2)
    p.add_argument("--keep-epochs", type=int, default=5)
    return p


def validate_config(config):
    if config.get("schema_version") != 1:
        raise ValueError("Expected experiment schema_version=1")
    if not isinstance(config.get("experiment"), str) or not config["experiment"]:
        raise ValueError("Experiment name is required")
    training = config["training"]
    for field in ("epochs", "batch_size"):
        value = training[field]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"training.{field} must be a positive integer")
    if training.get("optimizer") != "Adam" or training.get("scheduler") != "none":
        raise ValueError("This execution version implements Adam without a scheduler")
    if training.get("gradient_accumulation_steps", 1) != 1:
        raise ValueError("Gradient accumulation is not silently substituted for batch size")
    if not isinstance(training.get("amp"), bool):
        raise ValueError("training.amp must be boolean")
    if isinstance(training["seed"], bool) or not isinstance(training["seed"], int) or training["seed"] < 0:
        raise ValueError("training.seed must be a nonnegative integer")
    if not math.isfinite(training["lr"]) or training["lr"] <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if "early_stopping" in training:
        policy = training["early_stopping"]
        if not isinstance(policy, dict) or set(policy) != {"min_epochs", "patience", "min_delta"}:
            raise ValueError("Early stopping requires min_epochs, patience, and min_delta")
        for key in ("min_epochs", "patience"):
            value = policy[key]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= training["epochs"]:
                raise ValueError(f"Invalid early_stopping.{key}")
        delta = policy["min_delta"]
        if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or delta < 0:
            raise ValueError("early_stopping.min_delta must be finite and nonnegative")
    for field in ("selection_scenarios", "test_scenarios"):
        names = config["evaluation"][field]
        if not isinstance(names, list) or not names or len(names) != len(set(names)):
            raise ValueError(f"evaluation.{field} must be a nonempty, duplicate-free list")
        if not all(name in STANDARD_SCENARIOS | ORBIT_TEST_SCENARIOS for name in names):
            raise ValueError(f"Unknown evaluation scenario in {field}")
    if not set(config["evaluation"]["selection_scenarios"]).issubset(config["evaluation"]["test_scenarios"]):
        raise ValueError("Selection scenarios must also be included in the reported test grid")
    kd = config.get("distillation", {})
    if kd.get("enabled"):
        if not (math.isfinite(kd["weight"]) and kd["weight"] >= 0
                and math.isfinite(kd["temperature"]) and kd["temperature"] > 0
                and 0 <= kd["min_confidence"] <= 1):
            raise ValueError("Invalid distillation weight/temperature/confidence")
    return training


def validate_teacher_metadata(payload, fold, identity):
    """A teacher may only supervise its own training fold and normalization."""
    source = payload.get("run_identity", {})
    if payload.get("fold") != fold or source.get("experiment_fold", source.get("fold")) != fold:
        raise ValueError("Teacher belongs to another experiment fold")
    if source.get("metadata_sha256") != identity["metadata_sha256"]:
        raise ValueError("Teacher dataset metadata differs")
    if source.get("normalization_sha256") != identity["normalization_sha256"]:
        raise ValueError("Teacher normalization differs from the student's training-fold statistics")
    if source.get("split_ids_sha256", {}).get("train") != identity["split_ids_sha256"]["train"]:
        raise ValueError("Teacher training IDs differ")
    if source.get("protocol_fingerprint") != identity["base_protocol_fingerprint"]:
        raise ValueError("Teacher preprocessing protocol differs")
    if str(payload.get("model_config", {}).get("variant", "")).lower() != "b2":
        raise ValueError("The bundled complete-observation teacher must be the B2 model")


def _teacher(config, fold, identity, device, factory=None):
    path = project_path(config["distillation"]["teacher_pattern"].format(fold=fold))
    payload = torch.load(path, map_location="cpu", weights_only=False)
    validate_teacher_metadata(payload, fold, identity)
    if factory is None:
        from oatf.models.fusion_segmenter import CrossModalSegmenter
        factory = CrossModalSegmenter
    # Teacher initialization is overwritten by the saved weights. Do not let
    # that otherwise irrelevant random initialization perturb student dropout.
    cpu_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        teacher = factory(payload["model_config"]).to(device)
        teacher.load_state_dict(payload["model_state"], strict=True)
    finally:
        torch.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


def _identity(config, fold, dataset, epochs, smoke, teacher_path, *, implementation=None):
    protocol = dataset.protocol
    ids = {s: dataset.metadata.ids_for_folds(protocol.folds_for(fold, s))
           for s in ("train", "val", "test")}
    norm = project_path(config["data"]["normalization_dir"]) / f"fold_{fold}.json"
    identity = {
        "schema_version": 1, "experiment": config["experiment"], "experiment_fold": fold,
        "config_sha256": canonical_sha256(config), "model": config["model"],
        "modules": config["modules"], "training": {k: v for k, v in config["training"].items() if k != "num_workers"},
        "augmentation": config["augmentation"], "distillation": config["distillation"],
        "evaluation": config["evaluation"], "mixture_version": MIXTURE_VERSION,
        "effective_epochs": epochs, "smoke_run": smoke,
        "base_protocol_fingerprint": protocol.fingerprint,
        "training_fingerprint": canonical_sha256({"training": config["training"], "augmentation": config["augmentation"],
                                                  "distillation": config["distillation"], "evaluation": config["evaluation"]}),
        "metadata_sha256": dataset.metadata.sha256,
        "normalization_sha256": sha256(norm),
        "split_ids_sha256": {s: canonical_sha256(v) for s, v in ids.items()},
        "implementation_fingerprint": implementation if implementation is not None else implementation_fingerprint(),
        "teacher_sha256": sha256(teacher_path) if teacher_path is not None and teacher_path.is_file() else None,
    }
    return identity, ids, norm


def validate_identity(saved, current, *, evaluation=False):
    if evaluation:
        keys = ["experiment", "experiment_fold", "model", "modules", "training_fingerprint",
                "base_protocol_fingerprint", "metadata_sha256", "normalization_sha256",
                "split_ids_sha256", "implementation_fingerprint"]
    else:
        keys = set(saved) | set(current)
    differences = [key for key in keys if saved.get(key) != current.get(key)]
    if differences:
        raise ValueError("Checkpoint identity mismatch: " + ", ".join(sorted(differences)))


def _serial(result):
    return {key: value.tolist() if torch.is_tensor(value) else value for key, value in result.items()}


def _check_coverage(result, loader, cap):
    expected = list(loader.dataset.patch_ids)
    seen = result["patch_ids"]
    complete = (not result["interrupted"] and cap is None and result["sample_count"] == len(expected)
                and len(seen) == len(set(seen)) and sorted(seen) == sorted(expected))
    if cap is None and not result["interrupted"] and not complete:
        raise ValueError("Evaluation/training did not cover each expected patch exactly once")
    return complete


def _resolve_checkpoint(value, run_dir):
    return run_dir / (value + ".pt") if value in ("best", "last") else Path(value).expanduser().resolve()


def early_stop_point(history, policy):
    """Return the first eligible epoch, or None if patience has not expired."""
    if policy is None:
        return None
    reference_score, reference_epoch = None, None
    for epoch, row in enumerate(history, 1):
        score = row["validation_score"]
        if row["epoch"] != epoch or not math.isfinite(score):
            raise ValueError("Early stopping requires a contiguous, finite validation history")
        if reference_score is None or score > reference_score + policy["min_delta"]:
            reference_score, reference_epoch = score, epoch
        if epoch >= policy["min_epochs"] and epoch - reference_epoch >= policy["patience"]:
            return {"epoch": epoch, "reference_epoch": reference_epoch,
                    "validation_epochs_without_improvement": epoch - reference_epoch}
    return None


def completion_reason(last, best, config):
    """Certify the declared budget or the first proven early stopping boundary."""
    if last is None or last.get("best_epoch") != best.get("epoch"):
        return None, None
    budget = config["training"]["epochs"]
    policy = config["training"].get("early_stopping")
    epoch = last.get("epoch")
    if policy is None:
        return ("max_epochs" if epoch == budget else None), None
    history = last.get("history", [])
    if not history or len(history) != epoch or epoch > budget:
        return None, None
    scenarios = config["evaluation"]["selection_scenarios"]
    for row in history:
        if row.get("smoke_run") is not False or row.get("selection_scenarios") != scenarios:
            return None, None
        train = row.get("train", {})
        if train.get("interrupted") is not False or not train.get("optimizer_steps") or not train.get("valid_pixels"):
            return None, None
        validation = row.get("validation", {})
        if set(validation) != set(scenarios) or any(validation[s].get("interrupted") is not False for s in scenarios):
            return None, None
        actual_score = sum(validation[s]["metrics"]["mIoU"] for s in scenarios) / len(scenarios)
        if actual_score != row["validation_score"]:
            return None, None
    best_row = max(history, key=lambda row: row["validation_score"])
    if (best_row["epoch"] != best["epoch"] or best_row["validation_score"] != best.get("best_val_score")
            or best_row["validation_score"] != last.get("best_val_score")):
        return None, None
    trigger = early_stop_point(history, policy)
    if trigger is not None and trigger["epoch"] != epoch:
        return None, None
    proof = {"policy": policy, "trigger": trigger}
    if epoch == budget:
        return "max_epochs", proof
    return ("early_stopping" if trigger is not None else None), proof


def _test(args, config, model, loaders, identity, reporter, epochs, smoke, device, amp, stop):
    path = _resolve_checkpoint(args.checkpoint, args.run_dir)
    # Test needs only model weights on the GPU. Optimizer and RNG stay on CPU.
    checkpoint = load_checkpoint(path, device="cpu")
    validate_identity(checkpoint["run_identity"], identity, evaluation=True)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    last_path = args.run_dir / "last.pt"
    last = load_checkpoint(last_path, device="cpu") if last_path.is_file() else None
    if last is not None:
        validate_identity(last["run_identity"], identity, evaluation=True)
    scenarios = {}
    for name, loader in loaders.items():
        reporter.write("test", {"scenario": name, "epoch": checkpoint["epoch"]}, force=True)
        folder = args.run_dir / "test" / name
        folder.mkdir(parents=True, exist_ok=True)
        result = run_epoch(model, loader, device=device, amp=amp,
            max_batches=args.max_test_batches, stop_requested=stop,
            progress_callback=lambda details, scenario=name: reporter.write("test", {"scenario": scenario, **details}),
            prediction_callback=lambda example, dst=folder / "prediction_example.npz": _save_prediction(dst, example))
        if result["interrupted"]:
            reporter.write("test_stopped", {"scenario": name}, force=True, status="stopped")
            return {"status": "stopped", "formal_result": False}
        complete = _check_coverage(result, loader, args.max_test_batches)
        report = {"scenario": name, **_serial(result), "expected_sample_count": len(loader.dataset),
            "expected_test_ids": list(loader.dataset.patch_ids), "complete_coverage": complete,
            "manifest_fingerprint": getattr(loader.dataset, "manifest_fingerprint", None),
            "checkpoint_sha256": sha256(path), "checkpoint_epoch": checkpoint["epoch"],
            "prediction_scope": "single_example_patch_not_full_test_predictions"}
        atomic_json(folder / "results.json", report)
        atomic_json(folder / "confusion_matrix.json", report["confusion_matrix"])
        scenarios[name] = report
    reason, stopping_proof = completion_reason(last, checkpoint, config)
    last_complete = reason is not None
    formal = bool(not smoke and not checkpoint["run_identity"].get("smoke_run")
                  and last_complete and all(r["complete_coverage"] for r in scenarios.values())
                  and set(scenarios) == required_test_scenarios(config)
                  and device.type == "cuda" and amp)
    report = {"status": "complete", "phase": "test", "experiment": config["experiment"],
        "experiment_fold": args.fold, "formal_result": formal, "smoke_run": not formal,
        "training_completion_verified": last_complete, "last_epoch_completed": last.get("epoch") if last else None,
        "completion_reason": reason, "early_stopping": stopping_proof,
        "checkpoint": str(path.resolve()), "checkpoint_sha256": sha256(path),
        "checkpoint_epoch": checkpoint["epoch"], "best_epoch": checkpoint["epoch"],
        "best_val_score": checkpoint["best_val_score"],
        "selection_metric": "arithmetic_mean_validation_mIoU_over_declared_scenarios",
        "selection_scenarios": config["evaluation"]["selection_scenarios"],
        "trained_run_identity": checkpoint["run_identity"], "scenarios": scenarios}
    report.update(evaluation_device=str(device), effective_amp=bool(amp))
    atomic_json(args.run_dir / "test_results.json", report)
    reporter.write("complete", {"formal_result": formal, "best_epoch": checkpoint["epoch"],
        "completion_reason": reason, "last_epoch_completed": report["last_epoch_completed"],
        "clean_test_mIoU": scenarios.get("none", {}).get("metrics", {}).get("mIoU")}, force=True, status="complete")
    return report


def run_training(args, *, model_factory=None, loader_factory=None,
                 teacher_factory=None, stop_requested=None, previous_recipe=None):
    for field in ("epochs", "max_train_batches", "max_val_batches", "max_test_batches"):
        value = getattr(args, field, None)
        if value is not None and (isinstance(value, bool) or value < 1):
            raise ValueError(f"{field} must be positive")
    if min(args.step_save, args.keep_epochs, args.keep_steps) < 1:
        raise ValueError("Checkpoint interval and retention must be positive")
    if args.num_workers is not None and args.num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    if args.progress_seconds <= 0 or (args.evaluate_only and args.resume is not None):
        raise ValueError("Invalid progress interval or simultaneous evaluation/resume")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    training = validate_config(config)
    early_stopping = training.get("early_stopping")
    if previous_recipe is not None and (args.resume != "auto" or args.evaluate_only or early_stopping is None):
        raise ValueError("Stopping-policy migration requires --resume auto and an early-stopping policy")
    epochs = args.epochs if args.epochs is not None else training["epochs"]
    smoke = bool(args.epochs is not None or training["epochs"] != 100
                 or args.max_train_batches is not None or args.max_val_batches is not None
                 or args.max_test_batches is not None
                 or set(config["evaluation"]["test_scenarios"]) != required_test_scenarios(config)
                 or args.device != "cuda" or not training["amp"])
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; CPU smoke requires explicit --device cpu")
    amp = bool(training["amp"] and device.type == "cuda")
    workers = args.num_workers if args.num_workers is not None else training.get("num_workers", 2)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    reporter = RunReporter(args.run_dir, interval=args.progress_seconds, epochs=epochs, device=device)
    requested = {"value": False, "signal": None}
    def signal_stop(signum, frame):
        del frame
        requested.update(value=True, signal=signum)
    def stop():
        return requested["value"] or bool(stop_requested is not None and stop_requested())
    handlers = {}
    with RunLock(args.run_dir):
        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                handlers[signum] = signal.getsignal(signum); signal.signal(signum, signal_stop)
            seed = training["seed"]
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
            factory = loader_factory or build_loader
            loaders = {}
            if args.evaluate_only:
                tests = {name: factory(config, args.data_root, args.fold, "test", scenario=name,
                    teacher=False, num_workers=workers) for name in config["evaluation"]["test_scenarios"]}
                sample = next(iter(tests.values())).dataset
            else:
                loaders["train"] = factory(config, args.data_root, args.fold, "train", teacher=bool(config["distillation"]["enabled"]), num_workers=workers)
                for name in config["evaluation"]["selection_scenarios"]:
                    loaders["val:" + name] = factory(config, args.data_root, args.fold, "val", scenario=name, teacher=False, num_workers=workers)
                sample = loaders["train"].dataset
            teacher_path = project_path(config["distillation"]["teacher_pattern"].format(fold=args.fold)) if config["distillation"]["enabled"] else None
            if teacher_path is not None and not args.evaluate_only and not teacher_path.is_file():
                raise FileNotFoundError(f"Teacher not found: {teacher_path}")
            identity, ids, norm = _identity(config, args.fold, sample, epochs, smoke, teacher_path)
            resolved = {"config": config, "run_identity": identity,
                "data_root": str(args.data_root.resolve()), "device": str(device), "effective_amp": amp,
                "effective_epochs": epochs, "num_workers": workers, "smoke_run": smoke,
                "environment": {"python": platform.python_version(), "torch": torch.__version__,
                    "numpy": np.__version__, "platform": platform.platform()}}
            reporter.context.update(early_stopping=early_stopping)
            if model_factory is None:
                raise ValueError("Use the train_v2.py entry point to select an adapter")
            model = model_factory(config).to(device)
            if args.evaluate_only:
                return _test(args, config, model, tests, identity, reporter, epochs, smoke, device, amp, stop)
            last_path = args.run_dir / "last.pt"
            if last_path.is_file() and args.resume is None:
                raise FileExistsError("Existing last.pt; use --resume auto or a new run directory")
            optimizer = torch.optim.Adam(model.parameters(), lr=training["lr"],
                betas=tuple(training.get("betas", [.9, .999])),
                eps=training.get("epsilon", 1e-8), weight_decay=training.get("weight_decay", 0.0))
            # A short FP16 probe can lose both initial updates with the 65536 default.
            scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128.)
            resolved['amp_init_scale'] = 128. if amp else None
            teacher = _teacher(config, args.fold, identity, device, teacher_factory) if config["distillation"]["enabled"] else None
            start_epoch = global_step = 0
            cursor = None
            best_score, best_epoch, best_state, history = None, None, None, []
            trigger = None
            if args.resume is not None:
                path = last_path if args.resume == "auto" else _resolve_checkpoint(args.resume, args.run_dir)
                if path.is_file():
                    checkpoint = load_checkpoint(path, device="cpu")
                    migration = None
                    if checkpoint["run_identity"] != identity and previous_recipe is not None:
                        old_config, old_fingerprint = previous_recipe
                        old_identity, _, _ = _identity(old_config, args.fold, sample, epochs, smoke, teacher_path,
                                                       implementation=old_fingerprint)
                        validate_identity(checkpoint["run_identity"], old_identity)
                        old_resolved = checkpoint.get("resolved_config", {})
                        for key in ("data_root", "device", "effective_amp", "effective_epochs", "num_workers", "smoke_run"):
                            if old_resolved.get(key) != resolved[key]:
                                raise ValueError(f"Cannot migrate changed runtime setting {key}")
                        if old_resolved.get("config") != old_config:
                            raise ValueError("Saved resolved configuration differs from the previous project")
                        migration = {"previous_implementation_fingerprint": old_fingerprint,
                                     "previous_config_sha256": old_identity["config_sha256"],
                                     "checkpoint_epoch": checkpoint["epoch"], "early_stopping": early_stopping}
                    else:
                        validate_identity(checkpoint["run_identity"], identity)
                    if checkpoint.get("evaluation_only_checkpoint"):
                        raise ValueError("This repaired best checkpoint is for evaluation; resume last.pt")
                    model.load_state_dict(checkpoint["model_state"], strict=True)
                    optimizer.load_state_dict(checkpoint["optimizer_state"]); scaler.load_state_dict(checkpoint["scaler_state"])
                    restore_rng_state(checkpoint["rng_state"], loaders, device)
                    start_epoch, global_step = checkpoint["epoch"], checkpoint["global_step"]
                    best_score, best_epoch, history = checkpoint["best_val_score"], checkpoint["best_epoch"], checkpoint["history"]
                    cursor = checkpoint.get("cursor")
                    if cursor and cursor["epoch"] != start_epoch + 1:
                        raise ValueError("Cursor epoch mismatch")
                    trigger = early_stop_point(history, early_stopping)
                    if early_stopping is not None and (len(history) != start_epoch or
                            (trigger is not None and trigger["epoch"] < start_epoch)):
                        raise ValueError("Checkpoint history crossed the declared first stopping boundary")
                    reporter.started -= sum(row["elapsed_seconds"] for row in history)
                    if history:
                        reporter.context.update(epoch=start_epoch, best_epoch=best_epoch, best_val_score=best_score,
                                                epoch_seconds=history[-1]["elapsed_seconds"])
                    best_state = checkpoint["best_model_state"]
                    if history and (best_state is None or best_epoch is None):
                        raise ValueError("Missing best weights in checkpoint")
                    best_path = args.run_dir / "best.pt"
                    existing = load_checkpoint(best_path, device="cpu") if best_path.is_file() and history else None
                    if history and (existing is None or existing["epoch"] != best_epoch
                            or existing["run_identity"] != identity):
                        atomic_torch_save(best_path, {"checkpoint_version": 1, "epoch": best_epoch,
                            "best_epoch": best_epoch, "best_val_score": best_score,
                            "model_state": best_state, "run_identity": identity,
                            "resolved_config": resolved, "evaluation_only_checkpoint": True})
                    if migration is not None:
                        checkpoint.update(run_identity=identity, resolved_config=resolved,
                                          stopping_policy_migration=migration)
                        atomic_torch_save(last_path, checkpoint)
                        atomic_json(args.run_dir / "early_stop_migration.json", migration)
                    reporter.log(f"Completed epochs={start_epoch}, resume batch={(cursor or {}).get('batch',0) + 1}")
                    if history:
                        atomic_json(args.run_dir / "history.json", history)
                    del existing, checkpoint
                elif args.resume == "auto" and (history or (args.run_dir/"best.pt").exists()
                        or (args.run_dir/"history.json").exists() or any(args.run_dir.glob("ckpt_*.pt"))):
                    raise FileNotFoundError("Missing last.pt. Recover a matching snapshot into last.pt first.")
                elif args.resume != "auto":
                    raise FileNotFoundError(path)
            # A rejected resume must not overwrite the saved run's provenance.
            atomic_json(args.run_dir / "run_config.json", resolved)
            atomic_json(args.run_dir / "split_patch_ids.json", ids)
            atomic_json(args.run_dir / "normalization.json", json.loads(norm.read_text(encoding="utf-8")))
            for epoch in range(start_epoch + 1, epochs + 1):
                if stop() or trigger is not None:
                    break
                dataset = loaders["train"].dataset
                if hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(epoch - 1)
                reporter.context.update(epoch=epoch, best_epoch=best_epoch, best_val_score=best_score)
                generator = loaders["train"].generator
                if cursor:
                    generator.set_state(cursor["epoch_generator"])
                epoch_generator = generator.get_state().clone()
                started = time.monotonic() - (cursor or {}).get("elapsed", 0.)
                def save_step(state, halt):
                    step = state["batch"]
                    if not (halt or step % args.step_save == 0 or step == state["total"]
                            or (epoch == 1 and step == 5)):
                        return
                    state.update(epoch=epoch, epoch_generator=epoch_generator)
                    payload = dict(checkpoint_version=1, epoch=epoch-1,
                        global_step=global_step, cursor=state, model_state=model.state_dict(),
                        optimizer_state=optimizer.state_dict(), scaler_state=scaler.state_dict(),
                        run_identity=identity, resolved_config=resolved, best_val_score=best_score,
                        best_epoch=best_epoch, best_model_state=best_state, history=history,
                        rng_state=capture_rng_state(loaders, device))
                    atomic_torch_save(last_path, payload)
                    snapshot(last_path, "step", f"{epoch:04d}_{step:06d}", args.keep_steps)
                    reporter.log(f"Saved epoch={epoch} batch={step}/{state['total']} samples={state['samples']}")
                train = run_epoch(model, loaders["train"], device=device, optimizer=optimizer,
                    scaler=scaler, amp=amp, teacher=teacher, distillation=config["distillation"],
                    max_batches=args.max_train_batches, stop_requested=stop,
                    progress_callback=lambda d: reporter.write("train", d),
                    cursor=cursor, batch_callback=save_step)
                cursor = None
                if train["interrupted"]:
                    break
                _check_coverage(train, loaders["train"], args.max_train_batches)
                if not train["valid_pixels"] or not train["optimizer_steps"]:
                    raise FloatingPointError("Training epoch made no finite update on valid GT pixels")
                validation = {}
                for name in config["evaluation"]["selection_scenarios"]:
                    reporter.write("val", {"scenario": name}, force=True)
                    r = run_epoch(model, loaders["val:" + name], device=device, amp=amp,
                        max_batches=args.max_val_batches, stop_requested=stop,
                        progress_callback=lambda d, scenario=name: reporter.write("val", {"scenario": scenario, **d}),
                        prediction_callback=lambda e, scenario=name: _save_prediction(args.run_dir / f"val_{scenario}_example.npz", e))
                    if r["interrupted"]:
                        break
                    _check_coverage(r, loaders["val:" + name], args.max_val_batches)
                    if r["metrics"]["mIoU"] is None:
                        raise ValueError("No valid validation pixels; cannot choose a checkpoint")
                    validation[name] = _serial(r)
                if stop() or len(validation) != len(config["evaluation"]["selection_scenarios"]):
                    break
                score = sum(r["metrics"]["mIoU"] for r in validation.values()) / len(validation)
                improved = best_score is None or score > best_score
                global_step += train["optimizer_steps"]
                if improved:
                    best_score, best_epoch = score, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                record = {"epoch": epoch, "train": _serial(train), "validation": validation,
                    "validation_score": score, "selection_scenarios": config["evaluation"]["selection_scenarios"],
                    "best_val_score": best_score, "best_epoch": best_epoch,
                    "elapsed_seconds": time.monotonic() - started, "smoke_run": smoke}
                history.append(record)
                trigger = early_stop_point(history, early_stopping)
                checkpoint = {"checkpoint_version": 1, "epoch": epoch, "global_step": global_step,
                    "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(), "run_identity": identity, "resolved_config": resolved,
                    "best_val_score": best_score, "best_epoch": best_epoch, "best_model_state": best_state,
                    "history": history, "rng_state": capture_rng_state(loaders, device)}
                # The last checkpoint contains a CPU backup of best weights.
                # After power loss it can repair an uncommitted best.pt.
                if improved:
                    atomic_torch_save(args.run_dir / "best.pt", checkpoint)
                atomic_torch_save(last_path, checkpoint)
                snapshot(last_path, "epoch", f"{epoch:04d}", args.keep_epochs)
                atomic_json(args.run_dir / "history.json", history)
                reporter.event({"phase": "epoch_complete", **record})
                reporter.context.update(best_epoch=best_epoch, best_val_score=best_score)
                reporter.write("epoch_complete", {"epoch_seconds": record["elapsed_seconds"]}, force=True)
            if stop():
                reporter.write("stopped", {"message": "Resume from last.pt. Validation restarts if it was interrupted."}, force=True, status="stopped")
                return {"status": "stopped", "formal_result": False, "last_complete_epoch": history[-1]["epoch"] if history else 0}
            if not last_path.is_file():
                raise RuntimeError("No complete epoch was saved")
            last_epoch = history[-1]["epoch"]
            reason = "early_stopping" if trigger is not None and last_epoch < epochs else "max_epochs"
            if reason == "early_stopping":
                reporter.log(f"Early stopping at epoch {last_epoch}; "
                             f"{trigger['validation_epochs_without_improvement']} validation epochs without improvement")
            reporter.write("training_complete", {"best_epoch": best_epoch, "best_val_score": best_score,
                "completion_reason": reason, "last_epoch_completed": last_epoch, "early_stopping_trigger": trigger},
                force=True, status="trained")
            if args.test_after_training:
                del teacher
                tests = {name: factory(config, args.data_root, args.fold, "test", scenario=name,
                    teacher=False, num_workers=workers) for name in config["evaluation"]["test_scenarios"]}
                args.checkpoint = "best"
                return _test(args, config, model, tests, identity, reporter, epochs, smoke, device, amp, stop)
            return {"status": "trained", "formal_result": False, "best_epoch": best_epoch,
                    "best_val_score": best_score, "smoke_run": smoke, "completion_reason": reason,
                    "last_epoch_completed": last_epoch, "early_stopping_trigger": trigger}
        except Exception as exc:
            reporter.write("error", {"error_type": type(exc).__name__, "message": str(exc)},
                           force=True, status="oom" if isinstance(exc, torch.cuda.OutOfMemoryError) else "error")
            reporter.log(traceback.format_exc())
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def main(argv=None):
    result = run_training(build_parser().parse_args(argv))
    print(json.dumps({k: result.get(k) for k in ("status", "experiment", "formal_result", "smoke_run", "best_epoch")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
