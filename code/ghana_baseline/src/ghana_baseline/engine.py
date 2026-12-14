"""训练与评估循环（AMP、加权 CE、按 val mIoU 选 best checkpoint）。

协议要点（与原论文四作物任务 + 项目 protocol_v1_1 对齐）:
- 归一化统计仅来自训练划分；类别权重仅来自训练集四作物直方图；
- 四作物以外的像素以 IGNORE_INDEX 在训练损失、验证、测试中统一屏蔽；
- 每个 epoch 结束后在完整 val 上评价（不丢尾）；
- 以 val 四作物 mIoU 选择 best.pt；
- 测试只用 best.pt 跑一次，混淆矩阵累积后统一计算指标。
"""

from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from .constants import CROP_LABELS, IGNORE_INDEX, TRAIN_LABEL_HIST
from .metrics import confusion_update, metrics_from_confusion


def class_weights(region: str, num_classes: int, mode: str) -> torch.Tensor | None:
    """1/sqrt(freq) 逆频率权重（仅训练划分四作物直方图），归一化到均值 1。

    mode: "inv_sqrt"（默认，防多数类主导） | "none"（等权）。
    """
    if mode == "none":
        return None
    if mode != "inv_sqrt":
        raise ValueError(f"未知权重模式: {mode}")
    hist = TRAIN_LABEL_HIST[region]
    crop = CROP_LABELS[region]
    freq = np.asarray([hist[v] for v in crop], dtype=np.float64)
    w = 1.0 / np.sqrt(freq)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def make_grad_scaler(device: torch.device, amp: bool):
    """版本兼容的 GradScaler。

    PyTorch >= 2.3 提供 torch.GradScaler(device_type, ...)；
    更早版本只有 torch.cuda.amp.GradScaler(...)。
    """
    enabled = bool(amp and device.type == "cuda")
    try:
        return torch.GradScaler(device.type, enabled=enabled)  # PyTorch >= 2.3
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)      # PyTorch < 2.3


def move_batch(batch: dict, device: torch.device) -> dict:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if torch.is_tensor(v) else v
    return out


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, amp: bool = True) -> dict:
    model.eval()
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", enabled=amp and device.type == "cuda"):
            logits = model(batch)["logits"]
        preds = logits.float().argmax(dim=1).cpu().numpy()
        labels = batch["label"].cpu().numpy()
        confusion_update(cm, labels, preds, ignore_index=IGNORE_INDEX)
    out = metrics_from_confusion(cm)
    out["confusion_matrix"] = cm.tolist()
    return out


class EpochSampler(torch.utils.data.Sampler):
    """按 seed + 轮号重建样本顺序。游标由已处理样本数决定，独立于 worker 预取。"""

    def __init__(self, dataset, seed):
        self.size = len(dataset)
        self.seed = seed
        self.set_epoch(1)

    def set_epoch(self, epoch, offset=0):
        if not 0 <= offset <= self.size:
            raise ValueError(f"无效的样本游标 {offset}/{self.size}")
        self.epoch = epoch
        self.offset = offset

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch - 1)
        order = torch.randperm(self.size, generator=generator)
        return iter(order[self.offset:].tolist())

    def __len__(self):
        return self.size - self.offset


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False, allow_nan=False)
    os.replace(tmp, path)


def _snapshot(source, target):
    tmp = target.with_suffix(".pt.tmp")
    shutil.copyfile(source, tmp)
    os.replace(tmp, target)


def _rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def train_one_epoch(model, loader, optimizer, scaler, device, loss_fn, amp: bool,
                    clip_norm: float, scheduler=None, *, progress=None, on_batch=None) -> float:
    model.train()
    if progress is None:
        progress = {}
    class_weight = loss_fn.weight.cpu() if loss_fn.weight is not None else None
    for batch in loader:
        # 在 CPU 计算加权交叉熵的实际分母，避免逐批同步整张 CUDA 掩码。
        labels = batch["label"]
        targets = labels[labels != IGNORE_INDEX]
        if targets.numel():
            weight = float(class_weight[targets].sum()) if class_weight is not None else targets.numel()
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=amp and device.type == "cuda"):
                logits = model(batch)["logits"]
                loss = loss_fn(logits.float(), batch["label"])
            value = loss.detach().item()
            if not np.isfinite(value):
                raise FloatingPointError(f"训练损失非有限值，样本 {batch.get('id')}")
            scaler.scale(loss).backward()
            if clip_norm and clip_norm > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < before:
                progress["overflows"] = progress.get("overflows", 0) + 1
            elif scheduler is not None:
                scheduler.step()
            progress["numerator"] = progress.get("numerator", 0.0) + value * weight
            progress["weight"] = progress.get("weight", 0.0) + weight
        progress["samples"] = progress.get("samples", 0) + len(labels)
        progress["step"] = progress.get("step", 0) + 1
        if on_batch is not None:
            on_batch(progress)
    return progress.get("numerator", 0.0) / (progress.get("weight") or 1.0)


def save_checkpoint(path, model, optimizer, epoch, config, val_metrics,
                    scheduler=None, **extra):
    state = {
        "epoch": epoch, "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(), "config": config,
        "val_metrics": val_metrics, **extra,
    }
    if scheduler is not None:
        state["scheduler_state"] = scheduler.state_dict()
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def fit(model, train_loader, val_loader, config: dict, run_dir: str,
        device: torch.device, log_fn=print, resume_from: str | None = None) -> dict:
    """last.pt 为原子提交点，完整轮和轮内断点均可恢复。"""
    root = Path(run_dir)
    last_path = root / "last.pt"
    history_path = root / "history.json"
    epochs = int(config["epochs"])
    amp = bool(config.get("amp", True))
    clip_norm = float(config.get("clip_norm", 1.0))
    num_classes = int(config["num_classes"])
    interval = int(config.get("checkpoint_interval", 5))
    keep = int(config.get("keep_last_checkpoints", 3))
    step_interval = int(config.get("step_checkpoint_interval", 0))
    log_interval = max(1, int(config.get("log_interval", 25)))
    min_epochs = int(config.get("early_stop_min_epochs", 25))
    patience = int(config.get("early_stop_patience", 0))
    log_fn(f"[policy] max_epochs={epochs} min_epochs={min_epochs} patience={patience} "
           f"monitor=val_miou mode=max step_interval={step_interval} "
           f"checkpoint_interval={interval} keep={keep}")
    weights = class_weights(config["region"], num_classes, config.get("loss_weights", "inv_sqrt"))
    if weights is not None:
        log_fn(f"[loss] inv_sqrt 四作物类别权重 {weights.tolist()}")
        weights = weights.to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, ignore_index=IGNORE_INDEX)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(config["lr"]),
                                  weight_decay=float(config.get("weight_decay", 1e-4)))
    steps_per_epoch = len(train_loader)
    total_steps = epochs * steps_per_epoch
    warmup = int(config.get("warmup_steps", 0))

    def lr_lambda(step):
        if warmup > 0 and step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(total_steps - warmup, 1)
        return float(0.5 * (1.0 + np.cos(np.pi * min(progress, 1.0))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = make_grad_scaler(device, amp)
    history = []
    best = {"epoch": -1, "miou": -1.0}
    progress = {}
    start_epoch = 1
    bad_epochs = 0
    stop_reason = None

    def save_last(epoch, val):
        save_checkpoint(last_path, model, optimizer, epoch, config, val, scheduler,
                        scaler_state=scaler.state_dict(), rng_state=_rng_state(device),
                        history=history, best=best, bad_epochs=bad_epochs,
                        stop_reason=stop_reason, progress=progress,
                        step_in_epoch=progress.get("step", 0), steps_per_epoch=steps_per_epoch)

    def publish_epoch(epoch):
        # last.pt 先落盘。若在复制快照时中断，下次启动会从同一提交点重建。
        if epoch == best["epoch"]:
            _snapshot(last_path, root / "best.pt")
        if interval > 0 and keep > 0 and epoch % interval == 0:
            _snapshot(last_path, root / f"ckpt_epoch_{epoch:04d}.pt")
            for old in sorted(root.glob("ckpt_epoch_*.pt"))[:-keep]:
                old.unlink()
        write_json(history_path, {"history": history, "best": best,
                                  "bad_epochs": bad_epochs, "stop_reason": stop_reason})

    if resume_from:
        ckpt = torch.load(resume_from, map_location="cpu", weights_only=False)
        if ckpt.get("steps_per_epoch", steps_per_epoch) != steps_per_epoch:
            raise ValueError("训练集或批次数变化，无法定位已处理的批次")
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        if "scheduler_state" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        if "scaler_state" in ckpt and ckpt["scaler_state"]:
            scaler.load_state_dict(ckpt["scaler_state"])
        if "rng_state" in ckpt:
            _restore_rng(ckpt["rng_state"], device)
        epoch = int(ckpt["epoch"])
        progress = ckpt.get("progress", {})
        start_epoch = epoch if progress else epoch + 1
        if "history" in ckpt:
            history, best = ckpt["history"], ckpt["best"]
        elif history_path.exists():
            # 旧版 last.pt 只在整轮结束时写入，历史单独保存在 JSON。
            data = json.loads(history_path.read_text(encoding="utf-8"))
            history = [r for r in data["history"] if r["epoch"] <= epoch]
            if history:
                winner = max(history, key=lambda r: r["val_miou"])
                best = {"epoch": winner["epoch"], "miou": winner["val_miou"]}
        if "history" not in ckpt and ckpt.get("val_metrics"):
            if ckpt["val_metrics"]["miou"] > best["miou"]:
                best = {"epoch": epoch, "miou": ckpt["val_metrics"]["miou"]}
        bad_epochs = ckpt.get("bad_epochs", max(0, epoch - best["epoch"]))
        stop_reason = ckpt.get("stop_reason")
        if not progress:
            publish_epoch(epoch)
        if best["epoch"] > 0 and not (root / "best.pt").exists():
            _snapshot(root / f"ckpt_epoch_{best['epoch']:04d}.pt", root / "best.pt")
        log_fn(f"[resume] epoch={start_epoch} batches_done={progress.get('step', 0)} "
               f"best_epoch={best['epoch']} bad_epochs={bad_epochs} stop_reason={stop_reason}")
        del ckpt
        if stop_reason or start_epoch > epochs:
            return best

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.monotonic()
        resumed_seconds = progress.get("seconds", 0.0)
        offset = progress.get("samples", 0)
        if isinstance(train_loader.sampler, EpochSampler):
            train_loader.sampler.set_epoch(epoch, offset)
        elif offset:
            raise ValueError("轮内续训需要 EpochSampler")
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        def on_batch(state):
            step = state["step"]
            elapsed = time.monotonic() - t0
            state["seconds"] = resumed_seconds + elapsed
            checkpoint = step_interval > 0 and (step % step_interval == 0 or (epoch == 1 and step == 10))
            if checkpoint:
                save_last(epoch, None)
            if checkpoint or step % log_interval == 0 or step in (1, steps_per_epoch):
                peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
                avg_loss = state.get("numerator", 0.0) / (state.get("weight") or 1.0)
                speed = (state["samples"] - offset) / max(elapsed, 1e-6)
                log_fn(f"[train] epoch={epoch}/{epochs} step={step}/{steps_per_epoch} "
                       f"loss={avg_loss:.5f} lr={optimizer.param_groups[0]['lr']:.3g} "
                       f"samples/s={speed:.2f} peak_GiB={peak:.2f} "
                       f"updates={scheduler.last_epoch} overflows={state.get('overflows', 0)}"
                       + (" saved=last.pt" if checkpoint else ""))

        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, device,
                                     loss_fn, amp, clip_norm, scheduler,
                                     progress=progress, on_batch=on_batch)
        val = evaluate(model, val_loader, device, num_classes, amp)
        if not val["valid_pixels"]:
            raise ValueError("验证集没有四作物有效像素")
        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_oa": val["oa"], "val_macro_f1": val["macro_f1"],
                        "val_miou": val["miou"], "val_valid_pixels": val["valid_pixels"],
                        "lr": optimizer.param_groups[0]["lr"],
                        "updates": scheduler.last_epoch, "overflows": progress.get("overflows", 0),
                        "seconds": round(resumed_seconds + time.monotonic() - t0, 1)})
        progress = {}
        if val["miou"] > best["miou"]:
            best = {"epoch": epoch, "miou": val["miou"]}
        bad_epochs = epoch - best["epoch"]
        if patience > 0 and epoch >= min_epochs and bad_epochs >= patience:
            stop_reason = "early_stopping"
        elif epoch == epochs:
            stop_reason = "max_epochs"
        save_last(epoch, val)
        publish_epoch(epoch)
        log_fn(f"[epoch {epoch:03d}/{epochs}] loss={train_loss:.4f} "
               f"val_mIoU={100*val['miou']:.2f} val_OA={100*val['oa']:.2f} "
               f"val_mF1={100*val['macro_f1']:.2f} best_epoch={best['epoch']} "
               f"bad_epochs={bad_epochs} seconds={history[-1]['seconds']}")
        if stop_reason:
            log_fn(f"[stop] reason={stop_reason} epoch={epoch} best_epoch={best['epoch']}")
            break
    return best
