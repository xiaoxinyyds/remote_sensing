"""Auditable M2/M3 single-holdout pilot training; no test split is opened."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import platform
import random
import signal
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

from oatf.protocol import canonical_sha256
from oatf.training.checkpoint import (RunLock, atomic_json, atomic_torch_save,
    capture_rng_state, restore_rng_state, load_checkpoint)
from oatf.training.metrics import ConfusionMatrix
from .losses import confidence_masked_kl, prototype_contrastive_loss, _positive

PROJECT = Path(__file__).resolve().parents[3]
M2_SELECTION = ["none", "block_drop_30d", "block_drop_60d"]
STANDARD_SCENARIOS = {"none", "random_keep_75", "random_keep_50", "random_keep_25",
    "block_drop_15d", "block_drop_30d", "block_drop_45d", "block_drop_60d",
    "random_matched_30d", "random_matched_45d", "random_matched_60d", "optical_missing", "sar_missing",
    "s1a_missing", "s1d_missing"}


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def implementation_fingerprint():
    """Bind all project implementation files, including this runner."""
    root = PROJECT / "src"
    return canonical_sha256({p.relative_to(root).as_posix(): sha256(p)
                             for p in sorted(root.rglob("*.py"))})


def runtime_signature():
    result = {"torch": str(torch.__version__), "cuda_runtime": torch.version.cuda,
              "python": platform.python_version(), "gpu_name": None,
              "total_memory_bytes": None, "gpu_uuid": None}
    if torch.cuda.is_available():
        prop = torch.cuda.get_device_properties(0)
        result.update(gpu_name=prop.name, total_memory_bytes=prop.total_memory,
                      gpu_uuid=str(getattr(prop, "uuid", "unavailable")))
    return result


def _integer(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def validation_scenarios(config):
    evaluation = config["evaluation"]
    values = evaluation.get("validation_scenarios", evaluation.get("scenarios"))
    if values is None:
        raise ValueError("evaluation.validation_scenarios is required for the pilot")
    return values


def validate_config(config):
    if config.get("schema_version") != 1 or not isinstance(config.get("experiment"), str):
        raise ValueError("Expected schema_version=1 and an experiment name")
    if "test_scenarios" in config.get("evaluation", {}):
        raise ValueError("Pilot configuration must declare validation_scenarios, never test_scenarios")
    training = config["training"]
    if _integer(training["epochs"], "training.epochs") != 100:
        raise ValueError("Pilot maximum budget is predeclared as 100 epochs; use --epochs for a smoke override")
    _integer(training["batch_size"], "training.batch_size")
    _integer(training["seed"], "training.seed", 0)
    _integer(training.get("num_workers", 2), "training.num_workers", 0)
    _positive(training["lr"], "training.lr")
    _positive(training.get("weight_decay", 0.), "training.weight_decay", zero=True)
    if training.get("optimizer") not in ("Adam", "AdamW") or training.get("scheduler", "none") != "none":
        raise ValueError("Pilot supports Adam/AdamW without a scheduler")
    if training.get("gradient_accumulation_steps", 1) != 1:
        raise ValueError("Gradient accumulation must not silently alter the declared batch size")
    if not isinstance(training.get("amp"), bool):
        raise ValueError("training.amp must be boolean")
    es = training.get("early_stopping", {})
    if es != {"min_epochs": 40, "patience": 15, "min_delta": 0.0}:
        raise ValueError("Predeclared early stopping requires min_epochs=40, patience=15, min_delta=0")
    modalities = config["pilot"]["active_modalities"]
    if (not isinstance(modalities, list) or not modalities or len(set(modalities)) != len(modalities)
            or any(m not in ("s2", "s1a", "s1d") for m in modalities)):
        raise ValueError("pilot.active_modalities must uniquely list active sensors")
    selection = config["evaluation"]["selection_scenarios"]
    expected = ["none"] if config["experiment"].startswith("m3_") else M2_SELECTION
    if selection != expected:
        raise ValueError(f"Predeclared selection_scenarios must be {expected}")
    grid = validation_scenarios(config)
    if (not isinstance(grid, list) or not grid or len(grid) != len(set(grid))
            or any(s not in STANDARD_SCENARIOS for s in grid)
            or not set(selection).issubset(grid)):
        raise ValueError("Invalid or incomplete validation scenario grid")
    kd, proto = config.get("distillation", {}), config.get("prototype", {})
    for name, loss in (("distillation", kd), ("prototype", proto)):
        if not isinstance(loss.get("enabled", False), bool):
            raise ValueError(f"{name}.enabled must be boolean")
        _positive(loss.get("weight", .2 if name == "distillation" else .1), f"{name}.weight", zero=True)
        _positive(loss.get("temperature", 2. if name == "distillation" else .1), f"{name}.temperature")
    if kd.get("enabled"):
        if (kd.get("weight") != .2 or kd.get("temperature") != 2.
                or kd.get("min_confidence") != .7 or not kd.get("teacher_checkpoint") or not kd.get("teacher_config")):
            raise ValueError("Pilot KD is fixed to weight=.2, T=2, confidence=.7 and an authenticated clean teacher")
    if proto.get("enabled"):
        if not config["experiment"].startswith("m3_"):
            raise ValueError("The pilot prototype objective is an M3-only ablation")
        if proto.get("weight") != .1 or proto.get("temperature") != .1:
            raise ValueError("Pilot prototype weight=.1 and temperature=.1 are fixed")
        minimum = _integer(proto.get("min_samples_per_class", 2), "prototype.min_samples_per_class", 2)
        maximum = _integer(proto.get("max_samples_per_class", 64), "prototype.max_samples_per_class", minimum)
        if maximum > 64:
            raise ValueError("Pilot semantic prototypes are bounded to at most 64 pixels/class/modality")
    return training


@dataclass
class EarlyStopping:
    min_epochs: int = 40
    patience: int = 15
    min_delta: float = 0.
    bad_epochs: int = 0

    def update(self, score, best_score, epoch):
        if not math.isfinite(score):
            raise ValueError("Validation score must be finite")
        improved = best_score is None or score > best_score + self.min_delta
        self.bad_epochs = 0 if improved else self.bad_epochs + 1
        return improved, bool(epoch >= self.min_epochs and self.bad_epochs >= self.patience)


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=False)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(move_to_device(item, device) for item in value)
    return value


def _ids(value):
    return [int(i) for i in (value.tolist() if torch.is_tensor(value) else value)]


def _serial(value):
    if torch.is_tensor(value):
        return value.tolist()
    if isinstance(value, dict):
        return {key: _serial(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_serial(item) for item in value]
    return value


def run_epoch(model, loader, *, device, optimizer=None, scaler=None, amp=False,
              teacher=None, distillation=None, prototype=None, active_modalities=None,
              max_batches=None, progress_callback=None):
    """Finish a full declared pass; termination is honored at epoch commit."""
    device, training = torch.device(device), optimizer is not None
    kd, proto = distillation or {}, prototype or {}
    if not training and (teacher is not None or proto.get("enabled")):
        raise ValueError("Teacher and semantic prototype supervision are training-only")
    if teacher is not None:
        if any(p.requires_grad for p in teacher.parameters()):
            raise ValueError("Teacher parameters must be frozen")
        teacher.eval()
    if max_batches is not None:
        _integer(max_batches, "max_batches")
    model.train(training)
    matrix = ConfusionMatrix()
    sums = {"loss": 0., "ce_loss": 0., "kd_loss": 0., "prototype_loss": 0.}
    valid_pixels = count_batches = sample_count = updates = skipped = 0
    patch_ids, started = [], time.monotonic()
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    autocast = bool(amp and device.type == "cuda")
    with torch.enable_grad() if training else torch.no_grad():
        for source in islice(loader, total_batches):
            if "teacher" in source and teacher is None:
                raise ValueError("A complete-view teacher batch requires authenticated KD")
            student_source = source.get("student", source)
            batch = move_to_device(student_source, device)
            target, ids = batch["label"], _ids(student_source["patch_id"])
            if target.ndim != 3 or target.dtype != torch.int64 or len(ids) != len(target):
                raise ValueError("Labels and patch IDs must cover [B,H,W]")
            count = int((target != -100).sum())
            sample_count += len(ids); patch_ids.extend(ids); count_batches += 1
            if training:
                optimizer.zero_grad(set_to_none=True)
            if count:
                teacher_logits = None
                if teacher is not None:
                    if "teacher" not in source:
                        raise ValueError("KD requires paired complete-observation training views")
                    complete = move_to_device(source["teacher"], device)
                    if _ids(complete["patch_id"]) != ids or not torch.equal(complete["label"], target):
                        raise ValueError("Teacher/student training IDs or GT labels differ")
                    with torch.no_grad(), torch.autocast(device.type, enabled=False):
                        teacher_output = teacher(complete)
                        teacher_logits = (teacher_output["logits"] if isinstance(teacher_output, dict) else teacher_output).detach().float()
                    del complete, teacher_output
                with torch.autocast("cuda", dtype=torch.float16) if autocast else nullcontext():
                    output = model(batch, return_aux=True) if proto.get("enabled") else model(batch)
                    logits = output["logits"] if isinstance(output, dict) else output
                    if tuple(logits.shape) != (len(target), 19, *target.shape[-2:]):
                        raise ValueError("Segmentation logits must be [B,19,H,W]")
                    ce = F.cross_entropy(logits.float(), target, ignore_index=-100, reduction="sum") / count
                kl, semantic = ce.new_zeros(()), ce.new_zeros(())
                if teacher_logits is not None:
                    kl = confidence_masked_kl(logits, teacher_logits, target,
                        temperature=kd.get("temperature", 2.), min_confidence=kd.get("min_confidence", .7))
                if proto.get("enabled"):
                    semantic = prototype_contrastive_loss(output["prototype_features"], target,
                        temperature=proto.get("temperature", .1),
                        max_samples_per_class=proto.get("max_samples_per_class", 64),
                        min_samples_per_class=proto.get("min_samples_per_class", 2),
                        active_modalities=active_modalities,
                        feature_valid=output.get("prototype_valid"),
                        modality_present=output.get("prototype_present"))
                loss = ce + kd.get("weight", .2) * kl + proto.get("weight", .1) * semantic
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite objective; epoch will not be committed")
                if training:
                    if scaler is not None and scaler.is_enabled():
                        previous_scale = scaler.get_scale()
                        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                        updates += int(scaler.get_scale() >= previous_scale)
                    else:
                        loss.backward()
                        if any(not bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                            raise FloatingPointError("Nonfinite gradient; epoch will not be committed")
                        optimizer.step(); updates += 1
                for name, value in (("loss", loss), ("ce_loss", ce), ("kd_loss", kl), ("prototype_loss", semantic)):
                    sums[name] += float(value.detach()) * count
                valid_pixels += count
                matrix.update(logits.detach(), target)
                del output, logits, teacher_logits, loss, ce, kl, semantic
            else:
                skipped += 1
            if progress_callback is not None:
                elapsed = time.monotonic() - started
                progress_callback({"batch": count_batches, "total_batches": total_batches,
                    "sample_count": sample_count, "valid_pixels": valid_pixels, "optimizer_steps": updates,
                    "loss": sums["loss"] / valid_pixels if valid_pixels else None,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": elapsed / count_batches * (total_batches - count_batches)})
    return {**{k: v / valid_pixels if valid_pixels else None for k, v in sums.items()},
        "valid_pixels": valid_pixels, "sample_count": sample_count, "batch_count": count_batches,
        "total_batches": total_batches, "patch_ids": patch_ids, "optimizer_steps": updates,
        "skipped_all_ignore_batches": skipped, "metrics": matrix.compute(),
        "confusion_matrix": matrix.matrix.tolist(), "elapsed_seconds": time.monotonic() - started,
        "partial_dataset": max_batches is not None and max_batches < len(loader)}


def _coverage(result, loader, cap):
    expected, seen = _ids(loader.dataset.patch_ids), result["patch_ids"]
    complete = (cap is None and len(seen) == len(expected) and len(set(seen)) == len(seen)
                and sorted(seen) == sorted(expected) and result["sample_count"] == len(expected))
    if cap is None and not complete:
        raise ValueError("A declared pass did not cover every split patch exactly once")
    result.update(complete_coverage=complete, expected_sample_count=len(expected))
    return complete


class Reporter:
    def __init__(self, run_dir, interval, epochs):
        self.run_dir, self.interval, self.last = run_dir, interval, 0.
        self.context = {"epoch": 0, "epochs": epochs, "best_epoch": None, "best_val_score": None}

    def write(self, phase, details=None, *, force=False, status="running"):
        now = time.monotonic()
        if force or now - self.last >= self.interval:
            atomic_json(self.run_dir / "progress.json", {**self.context, "phase": phase,
                "status": status, "batch": 0, "total_batches": None, "loss": None,
                **(details or {}), "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "pilot_protocol": "singleholdout_train1235_val4", "formal_result": False})
            self.last = now


def _dataset_identity(dataset):
    identity = getattr(dataset, "identity", None)
    if not isinstance(identity, dict):
        raise ValueError("Pilot datasets must expose their authenticated identity")
    required = ("pilot_protocol_fingerprint", "metadata_sha256", "normalization_sha256",
                "training_ids_sha256", "validation_ids_sha256", "active_modalities", "split",
                "patch_ids_sha256", "patch_count")
    if any(key not in identity for key in required):
        raise ValueError("Dataset identity is missing pilot provenance")
    if identity["split"] not in ("train", "val"):
        raise ValueError("Only train and validation datasets belong to this pilot")
    ids = _ids(dataset.patch_ids)
    if len(ids) != identity["patch_count"] or canonical_sha256(ids) != identity["patch_ids_sha256"]:
        raise ValueError("Dataset IDs differ from the authenticated split identity")
    return identity


def _identity(config, loaders, args, epochs, smoke, device):
    train = _dataset_identity(loaders["train"].dataset)
    if train["split"] != "train":
        raise ValueError("Training loader has another split")
    protocol = getattr(loaders["train"].dataset, "protocol", None)
    if (protocol is None or list(protocol.folds_for(1, "train")) != [1, 2, 3, 5]
            or list(protocol.folds_for(1, "val")) != [4]):
        raise ValueError("Pilot requires literal train groups [1,2,3,5] and validation group [4]")
    common = ("pilot_protocol_fingerprint", "metadata_sha256", "normalization_sha256",
              "training_ids_sha256", "validation_ids_sha256", "active_modalities")
    expected_val = None
    manifests = {}
    for name, loader in loaders.items():
        current = _dataset_identity(loader.dataset)
        if any(current[k] != train[k] for k in common):
            raise ValueError("Pilot loaders disagree on split/normalization/modalities")
        if name != "train":
            if current["split"] != "val":
                raise ValueError("Evaluation loader must be validation-only")
            ids = _ids(loader.dataset.patch_ids)
            if expected_val is not None and ids != expected_val:
                raise ValueError("Validation scenarios must cover the same ordered patch IDs")
            expected_val = ids
            manifests[name] = getattr(loader.dataset, "manifest_fingerprint", None)
    if set(_ids(loaders["train"].dataset.patch_ids)) & set(expected_val or []):
        raise ValueError("Pilot training and validation IDs overlap")
    if [m.lower() for m in train["active_modalities"]] != config["pilot"]["active_modalities"]:
        raise ValueError("Dataset and model active modalities differ")
    return {"schema_version": 1, "experiment": config["experiment"], "experiment_fold": 1,
        "protocol": "pilot_singleholdout_train1235_val4", "train_groups": [1, 2, 3, 5], "validation_groups": [4],
        **{k: train[k] for k in common}, "config_sha256": canonical_sha256(config),
        "implementation_fingerprint": implementation_fingerprint(), "model": config["model"],
        "pilot": config["pilot"], "modules": config["modules"],
        "effective_epochs": epochs, "smoke_run": smoke, "device": str(device),
        "runtime_signature": runtime_signature(), "validation_manifest_fingerprints": manifests,
        "max_train_batches": getattr(args, "max_train_batches", None),
        "max_val_batches": getattr(args, "max_val_batches", None),
        "num_workers": getattr(args, "num_workers", None) if getattr(args, "num_workers", None) is not None else config["training"].get("num_workers", 2)}


def validate_identity(saved, current):
    differences = [key for key in set(saved) | set(current) if saved.get(key) != current.get(key)]
    if differences:
        raise ValueError("Checkpoint identity mismatch: " + ", ".join(sorted(differences)))


def validate_teacher_metadata(payload, identity, expected_config):
    source = payload.get("run_identity", {})
    if not payload.get("complete_epoch") or payload.get("epoch", 0) < 1:
        raise ValueError("Teacher must be a complete pilot epoch checkpoint")
    for key in ("protocol", "pilot_protocol_fingerprint", "metadata_sha256", "normalization_sha256",
                "training_ids_sha256", "validation_ids_sha256", "implementation_fingerprint", "model"):
        if source.get(key) != identity.get(key):
            raise ValueError(f"Teacher {key} differs from the pilot student")
    if source.get("config_sha256") != canonical_sha256(expected_config):
        raise ValueError("Teacher checkpoint does not match the declared teacher configuration")
    if source.get("smoke_run") or source.get("experiment") != expected_config["experiment"]:
        raise ValueError("Teacher must be the authenticated full-budget/early-stopped clean pilot teacher")
    if (expected_config.get("augmentation", {}).get("enabled")
            or expected_config.get("distillation", {}).get("enabled")
            or expected_config["modules"].get("gate_mode") != "none"
            or expected_config["modules"].get("sar_mode") != "independent"
            or expected_config["pilot"] != identity["pilot"]
            or expected_config["evaluation"]["selection_scenarios"] != M2_SELECTION):
        raise ValueError("Teacher must use the exact clean base model and predeclared M2 selection")


def _teacher(config, identity, device, model_factory):
    kd = config.get("distillation", {})
    if not kd.get("enabled"):
        return None, None
    path = project_path(kd["teacher_checkpoint"])
    declared = json.loads(project_path(kd["teacher_config"]).read_text(encoding="utf-8"))
    payload = load_checkpoint(path, device="cpu")
    validate_teacher_metadata(payload, identity, declared)
    completion_path = path.parent / "validation_results.json"
    if not completion_path.is_file():
        raise ValueError("Teacher needs its completed pilot validation report")
    completion = json.loads(completion_path.read_text(encoding="utf-8"))
    if (completion.get("status") != "complete" or completion.get("pilot_result") is not True
            or completion.get("formal_result") is not False
            or completion.get("checkpoint_sha256") != sha256(path)
            or completion.get("trained_run_identity") != payload["run_identity"]):
        raise ValueError("Teacher completion report does not authenticate this full pilot checkpoint")
    saved_config = payload.get("resolved_config", {}).get("config")
    if saved_config != declared:
        raise ValueError("Teacher saved configuration differs from its declared source")
    # Teacher construction does not consume the student's dropout RNG stream.
    rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    try:
        teacher = model_factory(declared).to(device)
        teacher.load_state_dict(payload["model_state"], strict=True)
    finally:
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    teacher.requires_grad_(False); teacher.eval()
    return teacher, sha256(path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", nargs="?", const="auto")
    parser.add_argument("--epochs", type=int, help="Smoke-only epoch override")
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-val-batches", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--progress-seconds", type=float, default=30.)
    return parser


def run(config, args, *, model_factory=None, loader_factory=None, stop_requested=None):
    """Train and evaluate the best epoch on every fixed validation scenario."""
    training = validate_config(config)
    for field in ("epochs", "max_train_batches", "max_val_batches"):
        if getattr(args, field, None) is not None:
            _integer(getattr(args, field), field)
    workers = getattr(args, "num_workers", None)
    if workers is not None:
        _integer(workers, "num_workers", 0)
    interval = _positive(getattr(args, "progress_seconds", 30.), "progress_seconds")
    device = torch.device(getattr(args, "device", "cuda"))
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; choose --device cpu explicitly for a CPU run")
    epochs = getattr(args, "epochs", None) or training["epochs"]
    smoke = any(getattr(args, field, None) is not None for field in ("epochs", "max_train_batches", "max_val_batches"))
    amp = bool(training["amp"] and device.type == "cuda")
    run_dir = Path(args.run_dir); run_dir.mkdir(parents=True, exist_ok=True)
    reporter = Reporter(run_dir, interval, epochs)
    requested, handlers = {"value": False, "signal": None}, {}
    def signal_stop(signum, frame):
        del frame
        requested.update(value=True, signal=signum)
    def stop():
        return requested["value"] or bool(stop_requested and stop_requested())
    if loader_factory is None:
        from .data import build_loader
        loader_factory = build_loader
    if model_factory is None:
        from oatf.models.pilot import build_model
        model_factory = build_model
    with RunLock(run_dir):
        try:
            if threading.current_thread() is threading.main_thread():
                for signum in (signal.SIGINT, signal.SIGTERM):
                    handlers[signum] = signal.getsignal(signum); signal.signal(signum, signal_stop)
            seed = training["seed"]
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
                torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
            loaders = {"train": loader_factory(config, args.data_root, "train", num_workers=workers)}
            for name in validation_scenarios(config):
                loaders["val:" + name] = loader_factory(config, args.data_root, "val", scenario=name, num_workers=workers)
            identity = _identity(config, loaders, args, epochs, smoke, device)
            model = model_factory(config).to(device)
            teacher, teacher_hash = _teacher(config, identity, device, model_factory)
            identity["teacher_sha256"] = teacher_hash
            optimizer_class = getattr(torch.optim, training["optimizer"])
            optimizer = optimizer_class(model.parameters(), lr=training["lr"],
                betas=tuple(training.get("betas", (.9, .999))), eps=training.get("epsilon", 1e-8),
                weight_decay=training.get("weight_decay", 0.))
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            resolved = {"config": config, "run_identity": identity, "data_root": str(Path(args.data_root).resolve()),
                "device": str(device), "effective_amp": amp, "effective_epochs": epochs,
                "smoke_run": smoke, "pilot_protocol": "singleholdout_train1235_val4",
                "formal_result": False, "environment": runtime_signature()}
            history, best_state = [], None
            best_score = best_epoch = None
            start_epoch = global_step = 0
            early = EarlyStopping(**training["early_stopping"])
            last_path, best_path = run_dir / "last.pt", run_dir / "best.pt"
            resume = getattr(args, "resume", None)
            if last_path.exists() and resume is None:
                raise FileExistsError("Run already has last.pt; choose --resume to continue it")
            if resume is not None:
                path = last_path if resume == "auto" else Path(resume)
                if path.exists():
                    saved = load_checkpoint(path, device=device)
                    validate_identity(saved["run_identity"], identity)
                    if not saved.get("complete_epoch") or saved.get("evaluation_only_checkpoint"):
                        raise ValueError("Resume requires a complete-epoch training checkpoint")
                    model.load_state_dict(saved["model_state"], strict=True)
                    optimizer.load_state_dict(saved["optimizer_state"]); scaler.load_state_dict(saved["scaler_state"])
                    restore_rng_state(saved["rng_state"], loaders, device)
                    start_epoch, global_step = saved["epoch"], saved["global_step"]
                    best_score, best_epoch = saved["best_val_score"], saved["best_epoch"]
                    history, best_state = saved["history"], saved["best_model_state"]
                    early = EarlyStopping(**saved["early_stopping"])
                    if len(history) != start_epoch or history[-1]["epoch"] != start_epoch:
                        raise ValueError("Checkpoint history does not end at its complete epoch")
                    if (not best_path.exists() or load_checkpoint(best_path, device="cpu")["epoch"] != best_epoch):
                        atomic_torch_save(best_path, {**saved, "epoch": best_epoch, "model_state": best_state,
                            "evaluation_only_checkpoint": True})
                elif resume != "auto":
                    raise FileNotFoundError(path)
            atomic_json(run_dir / "run_config.json", resolved)
            atomic_json(run_dir / "split_patch_ids.json", {"train": _ids(loaders["train"].dataset.patch_ids),
                "val": _ids(loaders["val:none"].dataset.patch_ids)})
            stop_reason = None
            if history and start_epoch >= early.min_epochs and early.bad_epochs >= early.patience:
                stop_reason = "early_stopping_patience_exhausted"
            for epoch in range(start_epoch + 1, epochs + 1):
                if stop_reason is not None or stop():
                    break
                if hasattr(loaders["train"].dataset, "set_epoch"):
                    loaders["train"].dataset.set_epoch(epoch - 1)
                reporter.context.update(epoch=epoch, best_epoch=best_epoch, best_val_score=best_score)
                reporter.write("train", force=True)
                train = run_epoch(model, loaders["train"], device=device, optimizer=optimizer,
                    scaler=scaler, amp=amp, teacher=teacher, distillation=config.get("distillation"),
                    prototype=config.get("prototype"), active_modalities=config["pilot"]["active_modalities"],
                    max_batches=getattr(args, "max_train_batches", None),
                    progress_callback=lambda details: reporter.write("train", details))
                _coverage(train, loaders["train"], getattr(args, "max_train_batches", None))
                if not train["valid_pixels"] or not train["optimizer_steps"]:
                    raise FloatingPointError("No finite optimizer update on nonvoid training GT")
                validation = {}
                for name in config["evaluation"]["selection_scenarios"]:
                    reporter.write("val", {"scenario": name}, force=True)
                    value = run_epoch(model, loaders["val:" + name], device=device, amp=amp,
                        max_batches=getattr(args, "max_val_batches", None),
                        progress_callback=lambda details, scenario=name: reporter.write("val", {"scenario": scenario, **details}))
                    _coverage(value, loaders["val:" + name], getattr(args, "max_val_batches", None))
                    if value["metrics"]["mIoU"] is None:
                        raise ValueError("Validation contains no nonvoid pixels")
                    validation[name] = value
                score = sum(v["metrics"]["mIoU"] for v in validation.values()) / len(validation)
                improved, early_stop = early.update(score, best_score, epoch)
                if improved:
                    best_score, best_epoch = score, epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                global_step += train["optimizer_steps"]
                history.append({"epoch": epoch, "train": train, "validation": validation,
                    "validation_score": score, "best_epoch": best_epoch, "best_val_score": best_score,
                    "early_stopping": asdict(early), "smoke_run": smoke})
                checkpoint = {"checkpoint_version": 1, "complete_epoch": True, "epoch": epoch,
                    "global_step": global_step, "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(), "scaler_state": scaler.state_dict(),
                    "rng_state": capture_rng_state(loaders, device), "run_identity": identity,
                    "resolved_config": resolved, "best_epoch": best_epoch, "best_val_score": best_score,
                    "best_model_state": best_state, "early_stopping": asdict(early), "history": history}
                # Commit last first: its best-weight backup repairs an interrupted best write.
                atomic_torch_save(last_path, checkpoint)
                if improved:
                    atomic_torch_save(best_path, checkpoint)
                atomic_json(run_dir / "history.json", history)
                reporter.context.update(best_epoch=best_epoch, best_val_score=best_score)
                reporter.write("epoch_complete", {"early_stopping": asdict(early)}, force=True)
                if early_stop:
                    stop_reason = "early_stopping_patience_exhausted"
            if stop():
                stopped = {"status": "stopped", "pilot_result": False, "formal_result": False,
                    "last_epoch_completed": history[-1]["epoch"] if history else 0,
                    "best_epoch": best_epoch, "signal": requested["signal"], "smoke_run": smoke,
                    "early_stop_reason": "stop_requested_after_complete_epoch"}
                reporter.write("stopped", stopped, force=True, status="stopped")
                return stopped
            if not last_path.exists() or best_state is None:
                raise RuntimeError("No complete epoch checkpoint exists")
            stop_reason = stop_reason or "max_epochs_reached"
            model.load_state_dict(best_state, strict=True)
            del teacher
            scenarios = {}
            for name in validation_scenarios(config):
                reporter.write("validation", {"scenario": name, "epoch": best_epoch}, force=True)
                value = run_epoch(model, loaders["val:" + name], device=device, amp=amp,
                    max_batches=getattr(args, "max_val_batches", None),
                    progress_callback=lambda details, scenario=name: reporter.write("validation", {"scenario": scenario, **details}))
                _coverage(value, loaders["val:" + name], getattr(args, "max_val_batches", None))
                value.update(scenario=name, checkpoint_epoch=best_epoch,
                    expected_validation_ids=_ids(loaders["val:" + name].dataset.patch_ids),
                    manifest_fingerprint=getattr(loaders["val:" + name].dataset, "manifest_fingerprint", None))
                scenarios[name] = value
                atomic_json(run_dir / "validation" / name / "results.json", value)
            last_epoch = history[-1]["epoch"]
            budget_done = last_epoch == training["epochs"] or (
                stop_reason == "early_stopping_patience_exhausted" and last_epoch >= early.min_epochs)
            complete = (not smoke and budget_done and all(v["complete_coverage"] for v in scenarios.values())
                        and all(r["train"]["complete_coverage"] and all(v["complete_coverage"] for v in r["validation"].values()) for r in history))
            result = {"status": "complete", "phase": "validation", "experiment": config["experiment"],
                "experiment_fold": 1, "pilot_protocol": "singleholdout_train1235_val4", "pilot_result": complete,
                "formal_result": False, "smoke_run": smoke, "training_completion_verified": budget_done,
                "last_epoch_completed": last_epoch, "best_epoch": best_epoch, "best_val_score": best_score,
                "early_stop_reason": stop_reason, "stop_reason": stop_reason, "early_stopping": asdict(early),
                "checkpoint": str(best_path.resolve()), "checkpoint_sha256": sha256(best_path),
                "checkpoint_epoch": best_epoch, "selection_scenarios": config["evaluation"]["selection_scenarios"],
                "selection_metric": "arithmetic_mean_validation_mIoU_over_predeclared_scenarios",
                "trained_run_identity": identity, "scenarios": scenarios, "evaluation_device": str(device),
                "effective_amp": amp, "updated_at_utc": datetime.now(timezone.utc).isoformat()}
            atomic_json(run_dir / "validation_results.json", result)
            reporter.write("complete", {"pilot_result": complete, "last_epoch_completed": last_epoch,
                "early_stop_reason": stop_reason}, force=True, status="complete")
            return result
        except Exception as exc:
            reporter.write("error", {"error_type": type(exc).__name__, "message": str(exc)}, force=True, status="error")
            raise
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)


def main(argv=None):
    args = build_parser().parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = run(config, args)
    print(json.dumps({key: result.get(key) for key in ("status", "experiment", "pilot_result", "formal_result",
        "smoke_run", "best_epoch", "last_epoch_completed", "early_stop_reason")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
