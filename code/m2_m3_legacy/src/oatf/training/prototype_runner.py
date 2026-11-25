"""Fixed-training-batch B2/M1 development smoke; never a formal experiment.

This deliberately repeats one training batch for a few successful optimizer
updates. It tests interfaces, gradients, AMP and checkpoint recovery, not
generalisation. Validation/test data are never loaded by this entry point.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from oatf.data import build_dataloader
from oatf.protocol import Protocol, canonical_sha256
from oatf.training.checkpoint import RunLock, atomic_json, atomic_torch_save, capture_rng_state, load_checkpoint, restore_rng_state
from oatf.training.engine import move_to_device

PROJECT = Path(__file__).resolve().parents[3]
SCOPE = "development_fixed_train_batch_smoke_not_formal_100_epoch_or_five_fold_result"


def project_path(value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT / path).resolve()


def assert_local_imports():
    import oatf
    from oatf.data import pastis_adapter
    expected = (PROJECT / "src").resolve()
    for module in (oatf, pastis_adapter):
        location = Path(module.__file__).resolve()
        if not location.is_relative_to(expected):
            raise RuntimeError(f"Prototype imported another project's module: {location}")


def implementation_fingerprint():
    base = PROJECT / "src" / "oatf"
    return canonical_sha256({p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(base.rglob("*.py"))})


def synthetic_batch(spatial=32, seed=1):
    """B4, independent T=5/7/9 axes; no dataset files are accessed."""
    generator = torch.Generator().manual_seed(seed)
    batch = {"modality_present": torch.ones((4, 3), dtype=torch.bool),
             "patch_id": -torch.arange(1, 5, dtype=torch.int64),
             "fold": torch.zeros(4, dtype=torch.int64)}
    for key, channels, maximum, interval in (("s2", 10, 5, 17), ("s1a", 3, 7, 6), ("s1d", 3, 9, 6)):
        lengths = torch.tensor([maximum, maximum - 1, maximum - 2, maximum], dtype=torch.int64)
        mask = torch.arange(maximum)[None, :] < lengths[:, None]
        images = torch.randn((4, maximum, channels, spatial, spatial), generator=generator)
        # A real all-zero image must remain observed because its mask is True.
        images[0, 0].zero_()
        batch[key] = images
        batch[f"dates_{key}"] = (torch.arange(maximum, dtype=torch.int64) * interval + channels).repeat(4, 1)
        batch[f"mask_{key}"] = mask
        batch[f"key_padding_mask_{key}"] = ~mask
        batch[f"lengths_{key}"] = lengths
    batch["label"] = torch.randint(0, 19, (4, spatial, spatial), generator=generator)
    return batch


def center_crop(batch, size):
    height, width = batch["label"].shape[-2:]
    if size > min(height, width):
        raise ValueError("crop-size exceeds the source image")
    top, left = (height - size) // 2, (width - size) // 2
    result = dict(batch)
    for key in ("s2", "s1a", "s1d", "label"):
        result[key] = batch[key][..., top:top + size, left:left + size].contiguous()
    return result, [top, left, top + size, left + size]


def resolve_device(name):
    device = torch.device(name)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Only an explicit cpu or cuda device is supported")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu explicitly for a CPU check.")
    return device


def gradient_summary(model):
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    finite = bool(gradients) and bool(torch.stack([torch.isfinite(g).all() for g in gradients]).all())
    if not finite:
        return False, None
    groups = {}
    for prefix in ("encoders.s2", "encoders.s1a", "encoders.s1d", "alignment", "alignment.time_bias_mlp"):
        values = [p.grad.detach().float().abs().sum() for name, p in model.named_parameters()
                  if name.startswith(prefix + ".") and p.grad is not None]
        groups[prefix] = float(torch.stack(values).sum()) if values else 0.0
    return True, groups


def optimization_attempt(model, batch, optimizer, scaler, *, device, amp):
    """One attempt; GradScaler can skip an overflow without counting an update."""
    optimizer.zero_grad(set_to_none=True)
    scale_before = float(scaler.get_scale())
    context = torch.autocast(device_type="cuda", dtype=torch.float16) if amp else nullcontext()
    with context:
        logits = model(batch)["logits"]
        target = batch["label"]
        valid = int((target != -100).sum())
        if valid == 0:
            raise ValueError("The fixed smoke batch has no valid semantic labels")
        loss = F.cross_entropy(logits, target, ignore_index=-100, reduction="sum") / valid
    if not bool(torch.isfinite(loss)):
        raise FloatingPointError("Nonfinite prototype loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    finite, gradients = gradient_summary(model)
    if not finite and not amp:
        raise FloatingPointError("Nonfinite gradients in an explicit non-AMP run")
    # For CUDA AMP, a nonfinite gradient makes scaler.step skip Adam and update
    # lowers the scale. The next attempt reuses the same full-date batch.
    scaler.step(optimizer)
    scaler.update()
    if finite and not bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()):
        raise FloatingPointError("An optimizer update produced nonfinite prototype weights")
    return {"loss": float(loss.detach()), "updated": finite, "gradients_finite": finite,
            "gradient_l1": gradients, "scale_before": scale_before, "scale_after": float(scaler.get_scale())}


def memory_summary(device):
    if device.type != "cuda":
        return {"peak_allocated_mib": None, "peak_reserved_mib": None}
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}


def _fixed_batch(config, args, protocol):
    if args.synthetic:
        source = synthetic_batch(spatial=args.crop_size, seed=config["training"]["seed"])
        loader = None
        normalization_sha = None
    else:
        normalizations = project_path(config["data"]["normalization_dir"])
        loader = build_dataloader(args.data_root, args.fold, "train", normalizations,
                                  protocol=protocol, num_workers=0)
        if loader.batch_size != 4:
            raise ValueError("Prototype data contract requires batch size 4")
        loader.generator.manual_seed(config["training"]["seed"])
        # Construct one deterministic training batch, then reuse it below. This
        # is a pipeline/overfit smoke, not an epoch or a validation estimate.
        source = next(iter(loader))
        normalization_sha = hashlib.sha256((normalizations / f"fold_{args.fold}.json").read_bytes()).hexdigest()
    source_height, source_width = source["label"].shape[-2:]
    batch, crop_box = center_crop(source, args.crop_size)
    identity = {
        "synthetic": args.synthetic, "split": "train", "experiment_fold": args.fold,
        "dataset_root": str(args.data_root.resolve()) if not args.synthetic else None,
        "protocol_fingerprint": protocol.fingerprint, "normalization_sha256": normalization_sha,
        "patch_ids": batch["patch_id"].tolist(), "source_spatial_size": [source_height, source_width],
        "crop_size": args.crop_size, "crop_box_top_left_bottom_right": crop_box,
        "temporal_sampling": "all_original_observations",
        "sequence_lengths": {k: batch[f"lengths_{k}"].tolist() for k in ("s2", "s1a", "s1d")},
        "visible_dates": {k: [batch[f"dates_{k}"][i][batch[f"mask_{k}"][i]].tolist() for i in range(4)]
                          for k in ("s2", "s1a", "s1d")},
    }
    return batch, loader, identity


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs" / "b2_local.json")
    parser.add_argument("--device", default="cuda", help="Defaults to cuda; CPU requires an explicit --device cpu")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--steps", type=int, default=6, help="Target successful optimizer updates, not epochs")
    parser.add_argument("--crop-size", type=int, default=64, help="Fixed centre crop; 128 keeps the full real patch")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--synthetic", action="store_true", help="Use random B4 T5/7/9 inputs instead of PASTIS-R")
    parser.add_argument("--resume", nargs="?", const="auto", default=None, help="Resume last successful update; optionally supply checkpoint path")
    return parser


def run_smoke(args, *, model_factory=None, stop_requested=None):
    assert_local_imports()
    torch.set_num_threads(2)
    if args.steps < 1 or args.crop_size < 16 or args.crop_size > 128 or args.crop_size % 8:
        raise ValueError("steps must be positive; crop-size must be 16..128 and divisible by 8")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    training = config["training"]
    variant = config["model"]["variant"]
    if variant not in ("b2", "m1") or training["batch_size"] != 4 or config["data"]["split"] != "train":
        raise ValueError("Only paired B2/M1 B4 training-batch development smokes are supported")
    if config["data"]["temporal_sampling"] != "all_original_observations":
        raise ValueError("This prototype must retain all original observation dates")
    max_attempts = training["max_attempts_per_update"]
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ValueError("max_attempts_per_update must be a positive integer")
    if not isinstance(training["amp"], bool):
        raise ValueError("training.amp must be boolean")
    device = resolve_device(args.device)
    amp = bool(training["amp"] and device.type == "cuda")
    args.data_root = args.data_root or Path(config["data"]["dataset_root"])
    args.run_dir = args.run_dir or PROJECT / "outputs" / "local_smoke" / f"{variant}_fold_{args.fold}"
    args.run_dir = args.run_dir.resolve()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    stop_requested = stop_requested or (lambda: False)
    seed = training["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.cuda.reset_peak_memory_stats(device)
    protocol = Protocol.from_file(project_path(config["data"]["protocol_path"]))
    batch_cpu, loader, data_identity = _fixed_batch(config, args, protocol)
    identity = {"scope": SCOPE, "model": config["model"], "training": training,
                "data": data_identity, "device_type": device.type, "effective_amp": amp,
                "implementation_fingerprint": implementation_fingerprint()}
    run_config = {
        "scope": SCOPE, "fixed_batch_only": True, "formal_result": False,
        "config": config, "run_identity": identity, "run_identity_sha256": canonical_sha256(identity),
        "target_updates": args.steps, "device": str(device), "effective_amp": amp,
        "environment": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                        "imported_source": str((PROJECT / "src" / "oatf").resolve()),
                        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
    }
    with RunLock(args.run_dir):
        config_path = args.run_dir / "run_config.json"
        checkpoint_path = args.run_dir / "prototype_last.pt"
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if previous["run_identity"] != identity:
                raise ValueError("Prototype resume identity mismatch: model/data/crop/precision/source must match")
            if args.resume is None:
                raise ValueError("Run directory already exists; use --resume or a new run-dir")
        elif args.resume not in (None, "auto"):
            # External trusted prototype checkpoints are checked below.
            pass
        atomic_json(config_path, run_config)
        completed, attempts = 0, 0
        started = time.perf_counter()
        last = None

        def progress(status, **extra):
            report = {"scope": SCOPE, "formal_result": False, "variant": variant, "status": status,
                      "completed_updates": completed, "target_updates": args.steps, "attempts": attempts,
                      "batch_size": 4, "crop_size": args.crop_size, "synthetic": args.synthetic,
                      "patch_ids": data_identity["patch_ids"], "sequence_lengths": data_identity["sequence_lengths"],
                      "elapsed_seconds_this_run": time.perf_counter() - started, **memory_summary(device),
                      "updated_at_utc": datetime.now(timezone.utc).isoformat(), **extra}
            atomic_json(args.run_dir / "progress.json", report)
            return report

        try:
            if model_factory is None:
                from oatf.models.fusion_segmenter import CrossModalSegmenter
                model_factory = CrossModalSegmenter
            model = model_factory(config["model"]).to(device)
            optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=training["lr"],
                                         betas=tuple(training["betas"]), eps=training["epsilon"], weight_decay=training["weight_decay"])
            scaler = torch.amp.GradScaler("cuda", enabled=amp)
            batch = move_to_device(batch_cpu, device)
            if args.resume is not None:
                resume_path = checkpoint_path if args.resume == "auto" else Path(args.resume).resolve()
                if resume_path.is_file():
                    checkpoint = load_checkpoint(resume_path, device=device)
                    if checkpoint.get("scope") != SCOPE or checkpoint.get("run_identity") != identity:
                        raise ValueError("Prototype checkpoint identity mismatch")
                    model.load_state_dict(checkpoint["model_state"])
                    optimizer.load_state_dict(checkpoint["optimizer_state"])
                    scaler.load_state_dict(checkpoint["scaler_state"])
                    completed, attempts = checkpoint["completed_updates"], checkpoint["attempts"]
                    restore_rng_state(checkpoint["rng_state"], loader, device)
                elif args.resume != "auto":
                    raise FileNotFoundError(resume_path)
            model.train()
            progress("running")
            while completed < args.steps and not stop_requested():
                for retry in range(max_attempts):
                    if stop_requested():
                        break
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    begin = time.perf_counter()
                    last = optimization_attempt(model, batch, optimizer, scaler, device=device, amp=amp)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    attempts += 1
                    if last["updated"]:
                        completed += 1
                        # Save a complete update boundary: weights, Adam, AMP
                        # scale and RNG. An interrupted attempt is replayed.
                        atomic_torch_save(checkpoint_path, {
                            "checkpoint_version": 1, "scope": SCOPE, "run_identity": identity,
                            "completed_updates": completed, "attempts": attempts,
                            "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                            "scaler_state": scaler.state_dict(), "rng_state": capture_rng_state(loader, device),
                        })
                    entry = {"completed_updates": completed, "target_updates": args.steps, "attempt": attempts,
                             "attempt_seconds": time.perf_counter() - begin, **last, **memory_summary(device)}
                    with (args.run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(entry, allow_nan=False) + "\n")
                    print(json.dumps({"variant": variant, **entry}, allow_nan=False), flush=True)
                    progress("running", last_attempt=entry)
                    if last["updated"]:
                        break
                else:
                    raise FloatingPointError("AMP could not complete a finite optimizer update after bounded scale retries")
            status = "complete" if completed >= args.steps else "paused"
            return progress(status, last_loss=last["loss"] if last else None,
                            resume_boundary="last_successful_optimizer_update", checkpoint=str(checkpoint_path))
        except Exception as exc:
            oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            progress("oom" if oom else "error", error_type=type(exc).__name__, message=str(exc),
                     resume_boundary="last_successful_optimizer_update")
            raise


def main(argv=None):
    args = build_parser().parse_args(argv)
    stopped = {"value": False}
    old_handlers = {}

    def request_stop(*unused):
        stopped["value"] = True

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            old_handlers[signum] = signal.signal(signum, request_stop)
        report = run_smoke(args, stop_requested=lambda: stopped["value"])
        print(json.dumps(report, ensure_ascii=False, indent=2))
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    main()
