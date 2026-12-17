"""Training/evaluation pass with optional frozen complete-view supervision."""
from __future__ import annotations

from contextlib import nullcontext
from itertools import islice
import time

import torch
from torch.nn import functional as F

from oatf.training.metrics import ConfusionMatrix
from .resumable import SkipProcessed
from .losses import confidence_masked_kl


def move_to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=False)
    if isinstance(value, dict):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def run_epoch(model, loader, *, device, optimizer=None, scaler=None, amp=False,
              teacher=None, distillation=None, max_batches=None,
              stop_requested=None, progress_callback=None,
              prediction_callback=None, cursor=None, batch_callback=None):
    """Only the student receives the degraded input; evaluation has no teacher.

    CE is divided by the exact number of non-void GT pixels. KL is computed
    in FP32 over the teacher-confident, non-void pixels by losses.py. Epoch
    loss diagnostics weight the batch objectives by their valid GT count.
    """
    device = torch.device(device)
    training = optimizer is not None
    if teacher is not None and not training:
        raise ValueError("A teacher must never run during validation/test")
    if max_batches is not None and (isinstance(max_batches, bool) or max_batches < 1):
        raise ValueError("max_batches must be a positive integer")
    kd = distillation or {}
    if teacher is not None:
        teacher.eval()
        if any(p.requires_grad for p in teacher.parameters()):
            raise ValueError("Teacher parameters must be frozen")
    model.train(training)
    matrix = ConfusionMatrix()
    total_batches = min(len(loader), max_batches) if max_batches else len(loader)
    sums = {"loss": 0.0, "ce_loss": 0.0, "kd_loss": 0.0}
    valid_pixels = sample_count = batch_count = skipped = updates = 0
    patch_ids, interrupted, example_saved = [], False, False
    prior_time = 0.
    if cursor:
        if not training or cursor["total"] != total_batches:
            raise ValueError("Incompatible partial epoch")
        sums = dict(cursor["sums"])
        patch_ids = list(cursor["patch_ids"])
        sample_count, batch_count = cursor["samples"], cursor["batch"]
        valid_pixels, skipped, updates = cursor["pixels"], cursor["skipped"], cursor["updates"]
        prior_time = cursor["elapsed"]
        matrix.matrix.copy_(cursor["matrix"])
        if (not 0 < batch_count <= total_batches or sample_count != len(patch_ids)
                or sample_count != min(batch_count * loader.batch_size, len(loader.dataset))
                or len(patch_ids) != len(set(patch_ids)) or int(matrix.matrix.sum()) != valid_pixels):
            raise ValueError("Invalid checkpoint cursor")
    started = time.monotonic() - prior_time
    context = torch.enable_grad() if training else torch.no_grad()
    amp_enabled = bool(amp and device.type == "cuda")
    # The data transforms here are deterministic per patch and epoch. The
    # generator must start before DataLoader draws its worker seed.
    def remaining_batches():
        bs = loader.batch_sampler
        original = bs.sampler
        full_batches = len(loader)
        if cursor:
            bs.sampler = SkipProcessed(original, loader.dataset, patch_ids.copy())
        try:
            iterator = iter(loader)
            yield from islice(iterator, total_batches - batch_count)
            if total_batches == full_batches and next(iterator, None) is not None:
                raise RuntimeError("Unexpected extra batch")
        finally:
            bs.sampler = original
    with context:
        for source in remaining_batches():
            student_source = source["student"] if "student" in source else source
            if "teacher" in source and teacher is None:
                raise ValueError("Unexpected complete teacher view without a KD teacher")
            batch = move_to_device(student_source, device)
            target = batch["label"]
            ids = student_source["patch_id"]
            ids = ids.tolist() if torch.is_tensor(ids) else list(ids)
            if len(ids) != target.shape[0]:
                raise ValueError("Patch IDs do not cover the batch")
            patch_ids.extend(int(i) for i in ids)
            sample_count += int(target.shape[0]); batch_count += 1
            count = int((target != -100).sum())
            if training:
                optimizer.zero_grad(set_to_none=True)
            if count:
                teacher_logits = None
                if teacher is not None:
                    if "teacher" not in source:
                        raise ValueError("KD requires a complete training-only teacher view")
                    teacher_batch = move_to_device(source["teacher"], device)
                    if not torch.equal(teacher_batch["patch_id"], batch["patch_id"]):
                        raise ValueError("Teacher/student patch IDs differ")
                    # Run the teacher first, then release all its intermediate
                    # features before retaining the student's autograd graph.
                    with torch.no_grad():
                        with torch.autocast("cuda", dtype=torch.float16) if amp_enabled else nullcontext():
                            output = teacher(teacher_batch)
                            teacher_logits = (output["logits"] if isinstance(output, dict) else output).detach()
                    del teacher_batch, output
                with torch.autocast("cuda", dtype=torch.float16) if amp_enabled else nullcontext():
                    output = model(batch)
                    logits = output["logits"] if isinstance(output, dict) else output
                    if tuple(logits.shape) != (target.shape[0], 19, *target.shape[1:]):
                        raise ValueError("Segmentation logits must be [B,19,H,W]")
                    summed_ce = F.cross_entropy(logits, target, ignore_index=-100, reduction="sum")
                    ce = summed_ce / count
                kl = ce.detach().new_zeros(())
                if teacher_logits is not None:
                    kl = confidence_masked_kl(logits, teacher_logits, target,
                        temperature=float(kd.get("temperature", 2.0)),
                        min_confidence=float(kd.get("min_confidence", .7)))
                loss = ce if teacher_logits is None else ce + float(kd.get("weight", .2)) * kl
                if training and isinstance(output, dict) and "training_loss" in output:
                    model_loss = output["training_loss"]
                    if not isinstance(model_loss, torch.Tensor) or model_loss.ndim != 0:
                        raise ValueError("Model-specific training_loss must be a scalar tensor")
                    loss = model_loss
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite objective; no parameter update was made")
                if training:
                    if scaler is not None and scaler.is_enabled():
                        old_scale = scaler.get_scale()
                        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
                        updates += int(scaler.get_scale() >= old_scale)
                    else:
                        loss.backward()
                        if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                            raise FloatingPointError("Nonfinite gradient; no parameter update was made")
                        optimizer.step(); updates += 1
                sums["loss"] += float(loss.detach()) * count
                sums["ce_loss"] += float(summed_ce.detach())
                sums["kd_loss"] += float(kl.detach()) * count
                valid_pixels += count
                matrix.update(logits.detach(), target)
                if prediction_callback is not None and not example_saved:
                    prediction_callback({"patch_id": int(ids[0]),
                        "prediction": logits[0].detach().argmax(0).cpu(),
                        "ground_truth": target[0].detach().cpu()})
                    example_saved = True
                del output, logits, teacher_logits, loss, ce, kl
            else:
                skipped += 1
            elapsed = time.monotonic() - started
            if progress_callback is not None:
                progress_callback({"batch": batch_count, "total_batches": total_batches,
                    "sample_count": sample_count, "valid_pixels": valid_pixels,
                    "optimizer_steps": updates,
                    "loss": sums["loss"] / valid_pixels if valid_pixels else None,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": elapsed / batch_count * (total_batches - batch_count)})
            halt = stop_requested is not None and stop_requested()
            if batch_callback is not None:
                batch_callback(dict(batch=batch_count, total=total_batches, sums=sums.copy(),
                    pixels=valid_pixels, samples=sample_count, updates=updates, skipped=skipped,
                    patch_ids=patch_ids.copy(), matrix=matrix.matrix, elapsed=elapsed), halt)
            if halt:
                interrupted = True
                break
    return {**{k: v / valid_pixels if valid_pixels else None for k, v in sums.items()},
        "valid_pixels": valid_pixels, "sample_count": sample_count,
        "batch_count": batch_count, "total_batches": total_batches,
        "patch_ids": patch_ids, "optimizer_steps": updates,
        "skipped_all_ignore_batches": skipped,
        "metrics": matrix.compute(), "confusion_matrix": matrix.matrix,
        "elapsed_seconds": time.monotonic() - started,
        "interrupted": interrupted,
        "partial_dataset": max_batches is not None and max_batches < len(loader)}
