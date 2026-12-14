#!/usr/bin/env python
"""Ghana / South Sudan 作物制图 baseline 训练入口。

用法:
  python train.py --config configs/ghana_late_fusion.json \
      --data-root /path/to/africa_crop_type_mapping_v1.0

训练完成后自动用 best.pt 在 test 划分上评估一次，写出:
  run_dir/
    config.json            实际生效配置（含命令行覆盖）
    train_stats.json       训练划分归一化统计（若现场计算）
    history.json           逐 epoch 训练/验证记录
    best.pt / last.pt      按 val mIoU 选择的最优与最后 checkpoint
    test_results.json      测试集四作物 OA / macro-F1 / mIoU 与累积混淆矩阵
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from ghana_baseline.constants import NUM_CLASSES  # noqa: E402
from ghana_baseline.dataset import AfricaCropDataset  # noqa: E402
from ghana_baseline.collate import africa_collate  # noqa: E402
from ghana_baseline.engine import EpochSampler, evaluate, fit, write_json  # noqa: E402
from ghana_baseline.models import build_model  # noqa: E402
from ghana_baseline.normalization import load_or_build_stats  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="JSON 配置路径")
    p.add_argument("--data-root", default=None, help="africa_crop_type_mapping_v1.0 所在路径")
    p.add_argument("--output-root", default=None, help="输出根目录（默认 ./outputs）")
    p.add_argument("--run-name", default=None, help="运行名（默认 <region>_<model>_<时间戳>）")
    p.add_argument("--epochs", type=int, default=None, help="覆盖配置中的 epochs")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--max-train-samples", type=int, default=None, help="仅调试：截断训练集")
    p.add_argument("--max-eval-samples", type=int, default=None, help="仅调试：截断 val/test")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cpu", action="store_true", help="强制 CPU（调试用）")
    p.add_argument("--overwrite", action="store_true",
                   help="允许覆盖已存在的同名输出目录（默认检测到已有结果即停止）")
    p.add_argument("--resume", action="store_true",
                   help="从 run_dir 下的 last.pt 断点续训（需与上次相同的 --run-name）")
    return p.parse_args()


def main():
    args = parse_args()
    if args.resume and args.overwrite:
        raise SystemExit("--resume 和 --overwrite 不能同时使用")
    with open(args.config) as f:
        config = json.load(f)
    for key in ("epochs", "batch_size", "lr", "num_workers", "seed"):
        val = getattr(args, key)
        if val is not None:
            config[key] = val
    if args.data_root is not None:
        config["data_root"] = args.data_root
    for key in ("max_train_samples", "max_eval_samples"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)

    region = config["region"]
    config["num_classes"] = NUM_CLASSES[region]
    seed = int(config.get("seed", 1))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    output_root = args.output_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    run_name = args.run_name or f"{region}_{config['model_type']}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(output_root, run_name)
    if os.path.isdir(run_dir) and not args.overwrite and not args.resume:
        existing = [f for f in ("best.pt", "last.pt", "history.json", "test_results.json")
                    if os.path.exists(os.path.join(run_dir, f))]
        if existing:
            raise SystemExit(
                f"输出目录已存在训练结果 {existing}: {run_dir}\n"
                "为避免覆盖，请更换 --run-name，或显式加 --overwrite 重新训练，"
                "或加 --resume 从 last.pt 续训。")
    os.makedirs(run_dir, exist_ok=True)

    resume_from = None
    result_path = Path(run_dir) / "test_results.json"
    config_path = Path(run_dir) / "config.json"
    if args.resume:
        resume_from = os.path.join(run_dir, "last.pt")
        if not os.path.exists(resume_from):
            raise SystemExit(f"--resume 需要已存在的 checkpoint: {resume_from}")
        if result_path.exists():
            print(f"已有完整测试结果，跳过重复评估 {result_path}")
            return
        if config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            mutable = {"data_root", "num_workers", "eval_batch_size", "log_interval",
                       "checkpoint_interval", "step_checkpoint_interval", "keep_last_checkpoints"}
            changed = sorted(k for k in previous.keys() | config.keys()
                             if k not in mutable and config.get(k) != previous.get(k))
            if changed:
                raise SystemExit(f"续训配置不匹配 {changed}")
    elif args.overwrite:
        result_path.unlink(missing_ok=True)

    def log(msg):
        line = f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(os.path.join(run_dir, "train.log"), "a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"run_dir={run_dir}")
    log(f"device={device} torch={torch.__version__} python={platform.python_version()}")
    if device.type == "cuda":
        log(f"gpu={torch.cuda.get_device_name(0)} vram={torch.cuda.get_device_properties(0).total_memory/1024**3:.1f}GiB")

    data_root = config.get("data_root")
    if not data_root or not os.path.isdir(data_root):
        raise SystemExit(
            "请通过 --data-root 或配置中的 data_root 指向 "
            "africa_crop_type_mapping_v1.0 目录（内含 ghana/ 与 southsudan/）")
    stats_path = os.path.join(run_dir, "train_stats.json")
    log("构建/读取训练划分归一化统计（仅 train split）...")
    stats = load_or_build_stats(data_root, region, stats_path)

    train_ds = AfricaCropDataset(data_root, region, "train", stats)
    val_ds = AfricaCropDataset(data_root, region, "val", stats)
    test_ds = AfricaCropDataset(data_root, region, "test", stats)
    if config.get("max_train_samples"):
        train_ds.ids = train_ds.ids[:config["max_train_samples"]]
    if config.get("max_eval_samples"):
        val_ds.ids = val_ds.ids[:config["max_eval_samples"]]
        test_ds.ids = test_ds.ids[:config["max_eval_samples"]]
    log(f"样本数 train={len(train_ds)} val={len(val_ds)} test={len(test_ds)} "
        f"num_classes={config['num_classes']}")

    generator = torch.Generator().manual_seed(seed)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=int(config["batch_size"]), sampler=EpochSampler(train_ds, seed),
        num_workers=int(config.get("num_workers", 4)), collate_fn=africa_collate,
        pin_memory=device.type == "cuda", generator=generator,
        persistent_workers=int(config.get("num_workers", 4)) > 0, drop_last=False)
    eval_workers = min(2, int(config.get("num_workers", 4)))
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=int(config.get("eval_batch_size", config["batch_size"])),
        shuffle=False, num_workers=eval_workers, collate_fn=africa_collate,
        generator=torch.Generator().manual_seed(seed + 1),
        pin_memory=device.type == "cuda", persistent_workers=eval_workers > 0)
    test_loader = torch.utils.data.DataLoader(
        test_ds, batch_size=int(config.get("eval_batch_size", config["batch_size"])),
        shuffle=False, num_workers=eval_workers, collate_fn=africa_collate,
        generator=torch.Generator().manual_seed(seed + 2),
        pin_memory=device.type == "cuda", persistent_workers=eval_workers > 0)

    model = build_model(config).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"模型参数: {n_params:,}")

    write_json(config_path, config)

    best = fit(model, train_loader, val_loader, config, run_dir, device, log,
               resume_from)
    log(f"训练结束: best_epoch={best['epoch']} best_val_mIoU={100*best['miou']:.2f}")

    # ---- 测试（仅 best.pt，一次） ----
    ckpt = torch.load(os.path.join(run_dir, "best.pt"), map_location="cpu", weights_only=False)
    if ckpt["epoch"] != best["epoch"]:
        raise RuntimeError("best.pt 与验证记录中的最佳轮次不一致")
    model.load_state_dict(ckpt["model_state"])
    test_metrics = evaluate(model, test_loader, device, config["num_classes"],
                            bool(config.get("amp", True)))
    log(f"TEST  mIoU={100*test_metrics['miou']:.2f} OA={100*test_metrics['oa']:.2f} "
        f"macroF1={100*test_metrics['macro_f1']:.2f} "
        f"valid_pixels={test_metrics['valid_pixels']}")

    result = {
        "region": region, "model_type": config["model_type"],
        "split_protocol": "official list_eval_partition.csv (0=train,1=val,2=test)",
        "metric_protocol": "original paper 4-crop task (raw labels 1-4); unknown(0)/multi-crop pixels masked via ignore_index in train/val/test; OA & macro-F1 per SustainBench official, mIoU added by this project",
        "best_epoch": best["epoch"], "best_val_miou": best["miou"],
        "test_metrics": test_metrics,
        "num_test_samples": len(test_ds),
        "seed": seed, "config": config,
        "finished_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    write_json(result_path, result)
    log(f"已写出 test_results.json")


if __name__ == "__main__":
    main()
