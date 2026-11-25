"""One train/validation/test pass, with explicit valid-pixel loss reduction."""

from __future__ import annotations

from contextlib import nullcontext
from itertools import islice
import time

import torch
from torch.nn import functional as F

from .metrics import ConfusionMatrix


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
              max_batches=None, progress_callback=None, stop_requested=None,
              prediction_callback=None):
    """Return metrics and raw confusion matrix; never lose an ignored GT pixel.

    A true all-ignore batch contributes zero pixels and performs no update.
    The stop callback is checked after a complete batch. Partial epochs are
    reported as interrupted and must be replayed from the last saved epoch.
    """
    device = torch.device(device)
    if max_batches is not None and (isinstance(max_batches, bool) or not isinstance(max_batches, int) or max_batches < 1):
        raise ValueError("max_batches must be None or a positive integer")
    training = optimizer is not None
    model.train(training)
    enabled_amp = bool(amp and device.type == "cuda")
    total_batches = len(loader)
    if max_batches is not None:
        total_batches = min(total_batches, max_batches)
    matrix = ConfusionMatrix()
    loss_sum, valid_pixels = 0.0, 0
    batch_count, sample_count, skipped_batches, updates = 0, 0, 0, 0
    patch_ids = []
    interrupted = False
    prediction_saved = False
    started = time.monotonic()
    grad_context = torch.enable_grad() if training else torch.no_grad()
    with grad_context:
        for index, source in enumerate(islice(loader, total_batches)):
            batch = move_to_device(source, device)
            target = batch["label"]
            count = int((target != -100).sum())
            sample_count += int(target.shape[0])
            batch_count += 1
            if "patch_id" in source:
                batch_ids = source["patch_id"]
                if isinstance(batch_ids, torch.Tensor):
                    batch_ids = batch_ids.detach().to("cpu").tolist()
                if len(batch_ids) != int(target.shape[0]):
                    raise ValueError("patch_id count differs from the batch size")
                patch_ids.extend(int(value) for value in batch_ids)
            if training:
                optimizer.zero_grad(set_to_none=True)
            if count:
                autocast_context = torch.autocast(device_type="cuda", dtype=torch.float16) if enabled_amp else nullcontext()
                with autocast_context:
                    result = model(batch)
                    logits = result["logits"] if isinstance(result, dict) else result
                    expected = (target.shape[0], 19, *target.shape[1:])
                    if tuple(logits.shape) != expected:
                        raise ValueError(f"Model logits shape {tuple(logits.shape)} differs from {expected}")
                    summed = F.cross_entropy(logits, target, ignore_index=-100, reduction="sum")
                    loss = summed / count
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite cross-entropy loss; no optimizer step was performed")
                if training:
                    if scaler is not None:
                        previous_scale = scaler.get_scale()
                        scaler.scale(loss).backward()
                        scaler.step(optimizer)
                        scaler.update()
                        updates += int(scaler.get_scale() >= previous_scale)
                    else:
                        loss.backward()
                        optimizer.step()
                        updates += 1
                loss_sum += float(summed.detach())
                valid_pixels += count
                matrix.update(logits.detach(), target)
                if prediction_callback is not None and not prediction_saved:
                    prediction_callback({
                        "patch_id": int(source["patch_id"][0]) if "patch_id" in source else None,
                        "prediction": logits[0].detach().argmax(0).to("cpu", torch.int64),
                        "ground_truth": target[0].detach().to("cpu", torch.int64),
                    })
                    prediction_saved = True
            else:
                skipped_batches += 1
            elapsed = time.monotonic() - started
            if progress_callback is not None:
                progress_callback({
                    "batch": batch_count, "total_batches": total_batches,
                    "sample_count": sample_count, "loss": loss_sum / valid_pixels if valid_pixels else None,
                    "valid_pixels": valid_pixels, "optimizer_steps": updates,
                    "elapsed_seconds": elapsed,
                    "eta_seconds": elapsed / batch_count * (total_batches - batch_count),
                })
            if stop_requested is not None and stop_requested():
                interrupted = True
                break
    return {
        "loss": loss_sum / valid_pixels if valid_pixels else None,
        "valid_pixels": valid_pixels, "sample_count": sample_count, "patch_ids": patch_ids,
        "batch_count": batch_count, "total_batches": total_batches,
        "skipped_all_ignore_batches": skipped_batches, "optimizer_steps": updates,
        "confusion_matrix": matrix.matrix, "metrics": matrix.compute(),
        "interrupted": interrupted, "partial_dataset": max_batches is not None and max_batches < len(loader),
        "elapsed_seconds": time.monotonic() - started,
    }
