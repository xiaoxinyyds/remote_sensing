"""Train-only 归一化统计（遵循项目 protocol_v1_1：只允许使用训练划分）。

统计对象为训练集中全部有效观测帧的全部像素，按模态/通道计算
mean/std，保存为 JSON；训练与评估共用同一份统计，不使用任何
val/test 信息，也不使用 SustainBench 公布的含全部划分常数。

s2 云掩码（s2_cloudmask）在 baseline 中不用于剔除时相——与
SustainBench 官方 loader 行为一致（其默认分支同样保留全部帧）。
"""

from __future__ import annotations

import json
import os

import numpy as np

from .constants import CHANNELS, PREFIX, SPLIT_IDS


def build_train_stats(data_root: str, region: str) -> dict:
    """遍历训练划分，累计 s1/s2 各通道的 sum / sqsum / count。"""
    region_dir = os.path.join(data_root, region)
    ids = _split_ids(region_dir, region)
    prefix = PREFIX[region]
    acc = {m: {"sum": np.zeros(CHANNELS[m], dtype=np.float64),
               "sq": np.zeros(CHANNELS[m], dtype=np.float64),
               "count": 0} for m in ("s1", "s2")}
    for i, sid in enumerate(ids):
        path = os.path.join(region_dir, "npy", f"{prefix}{sid}.npz")
        with np.load(path) as z:
            for m in ("s1", "s2"):
                arr = np.asarray(z[m], dtype=np.float64)  # [C,H,W,T]
                c = arr.shape[0]
                flat = arr.reshape(c, -1)
                acc[m]["sum"] += flat.sum(axis=1)
                acc[m]["sq"] += (flat * flat).sum(axis=1)
                acc[m]["count"] += flat.shape[1]
        if (i + 1) % 500 == 0:
            print(f"  [{region}] {i + 1}/{len(ids)}")
    stats = {}
    for m in ("s1", "s2"):
        mean = acc[m]["sum"] / acc[m]["count"]
        var = acc[m]["sq"] / acc[m]["count"] - mean * mean
        std = np.sqrt(np.maximum(var, 1e-12))
        stats[m] = {"mean": mean.tolist(), "std": std.tolist(),
                    "pixel_frames": int(acc[m]["count"])}
    stats["region"] = region
    stats["split"] = "train"
    stats["num_grids"] = len(ids)
    return stats


def _split_ids(region_dir: str, region: str) -> list:
    import csv
    out = []
    with open(os.path.join(region_dir, "list_eval_partition.csv")) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if int(row[2]) == SPLIT_IDS["train"]:
                out.append(row[1])
    return out


def load_or_build_stats(data_root: str, region: str, stats_path: str) -> dict:
    """读取已有统计；不存在时基于训练划分现场计算并保存。"""
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            stats = json.load(f)
        if stats.get("region") != region or stats.get("split") != "train":
            raise ValueError(f"统计文件与区域/划分不一致: {stats_path}")
        return stats
    stats = build_train_stats(data_root, region)
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=1)
    return stats
