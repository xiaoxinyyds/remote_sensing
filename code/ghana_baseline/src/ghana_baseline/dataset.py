"""Africa Crop Type Mapping 数据集读取（Ghana / South Sudan）。

每个样本:
- s1:   float32 [T1, 3, 64, 64]   Sentinel-1 (VV/VH/RATIO, dB)
- s2:   float32 [T2, 10, 64, 64]  Sentinel-2 十波段反射率
- dates_s1 / dates_s2: int64 [T]  观测日（自 0001-01-01 的序数日）
- label: int64 [64, 64]           四作物类别索引（0..3），其余像素为 IGNORE_INDEX(255)

不读取 PlanetScope（本研究主表不使用），不读取 s2_cloudmask
（baseline 保留全部时相，与 SustainBench 默认行为一致）。

归一化在 __getitem__ 内完成，统计只来自训练划分。
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import CROP_LABELS, IGNORE_INDEX, PREFIX, SPLIT_IDS


def _date_to_ordinal(text: str) -> int:
    return datetime.date(int(text[0:4]), int(text[5:7]), int(text[8:10])).toordinal()


class AfricaCropDataset(Dataset):
    def __init__(self, data_root: str, region: str, split: str, stats: dict):
        if split not in SPLIT_IDS:
            raise ValueError(f"未知划分: {split}")
        if region not in PREFIX:
            raise ValueError(f"未知区域: {region}")
        self.data_root = data_root
        self.region = region
        self.split = split
        self.region_dir = os.path.join(data_root, region)
        self.prefix = PREFIX[region]
        self.cache = None
        cache = os.environ.get("GHANA_ARRAY_CACHE")
        if region == "ghana" and cache:
            self.cache = Path(cache)
            manifest = json.loads((self.cache / "ready.json").read_text())
            source = Path(self.region_dir).resolve()
            split_hash = hashlib.sha256((source / "list_eval_partition.csv").read_bytes()).hexdigest()
            if manifest["source"] != str(source) or manifest["split_sha256"] != split_hash:
                raise ValueError("缓存与 Ghana 数据源或划分不匹配")
        self.ids = []
        with open(os.path.join(self.region_dir, "list_eval_partition.csv")) as f:
            reader = csv.reader(f)
            next(reader)
            for row in reader:
                if int(row[2]) == SPLIT_IDS[split]:
                    self.ids.append(row[1])
        if not self.ids:
            raise ValueError(f"{region}/{split} 没有样本")
        self.crop_labels = list(CROP_LABELS[region])
        self.num_classes = len(self.crop_labels)
        self.mean = {m: np.asarray(stats[m]["mean"], dtype=np.float32) for m in ("s1", "s2")}
        self.std = {m: np.asarray(stats[m]["std"], dtype=np.float32) for m in ("s1", "s2")}

    def __len__(self) -> int:
        return len(self.ids)

    def _load_series(self, sid: str, modality: str) -> tuple:
        path = os.path.join(self.region_dir, "npy", f"{self.prefix}{sid}.npz")
        jpath = os.path.join(self.region_dir, modality,
                             f"{modality}_{self.prefix}{sid}.json")
        if self.cache is not None:
            frames = self.cache / f"{modality}_{self.prefix}{sid}.npy"
            arr = np.load(frames, allow_pickle=False).astype(np.float32, copy=False)
        else:
            with np.load(path) as z:
                arr = np.asarray(z[modality], dtype=np.float32)
            arr = np.transpose(arr, (3, 0, 1, 2))
        arr = (arr - self.mean[modality][None, :, None, None]) \
            / self.std[modality][None, :, None, None]
        with open(jpath) as f:
            dates = json.load(f)["dates"]
        if len(dates) != arr.shape[0]:
            raise ValueError(f"{self.prefix}{sid} {modality} 日期数与帧数不一致")
        ordinals = np.asarray([_date_to_ordinal(d) for d in dates], dtype=np.int64)
        return arr, ordinals

    def __getitem__(self, index: int) -> dict:
        sid = self.ids[index]
        s1, dates_s1 = self._load_series(sid, "s1")
        s2, dates_s2 = self._load_series(sid, "s2")
        tpath = os.path.join(self.region_dir, "truth", f"{self.prefix}{sid}.npz")
        with np.load(tpath) as z:
            raw = np.asarray(z["truth"], dtype=np.int64)     # [H,W] 原始标签
        # 四作物口径：原始标签 1-4 映射为模型类别 0..3，
        # 其余像素（0 和大于 4 的标签）屏蔽为 IGNORE_INDEX，
        # 在训练损失 / 验证选模 / 测试混淆矩阵中统一跳过。
        mapped = np.full(raw.shape, IGNORE_INDEX, dtype=np.int64)
        for idx, crop_value in enumerate(self.crop_labels):
            mapped[raw == crop_value] = idx
        return {
            "id": f"{self.prefix}{sid}",
            "s1": torch.from_numpy(s1),
            "s2": torch.from_numpy(s2),
            "dates_s1": torch.from_numpy(dates_s1),
            "dates_s2": torch.from_numpy(dates_s2),
            "label": torch.from_numpy(mapped.astype(np.int64)),
            "raw_label": torch.from_numpy(raw),
        }
