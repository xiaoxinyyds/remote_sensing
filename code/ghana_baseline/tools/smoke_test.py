#!/usr/bin/env python
"""冒烟测试：真实数据小样本跑通 数据加载 -> 前向 -> 反传 -> 评估。

不替代正式训练，只验证工程链路可用：
  python tools/smoke_test.py --data-root /path/to/africa_crop_type_mapping_v1.0
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from ghana_baseline.constants import IGNORE_INDEX, NUM_CLASSES  # noqa: E402
from ghana_baseline.dataset import AfricaCropDataset  # noqa: E402
from ghana_baseline.collate import africa_collate  # noqa: E402
from ghana_baseline.engine import class_weights, evaluate, move_batch  # noqa: E402
from ghana_baseline.models import build_model  # noqa: E402
from ghana_baseline.normalization import build_train_stats  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--region", default="ghana")
    p.add_argument("--model-type", default="late_fusion")
    p.add_argument("--stats-samples", type=int, default=30,
                   help="最多用 30 个训练样本估算归一化，正式训练另算全量统计")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    if args.stats_samples < 1:
        p.error("--stats-samples must be positive")
    device = torch.device(args.device)
    print(f"[smoke] region={args.region} model={args.model_type} device={device}")

    # 用少量训练样本估算归一化，仅为链路测试（正式训练会自动用全量训练集）
    stats = _quick_stats(args.data_root, args.region, args.stats_samples)

    ds = AfricaCropDataset(args.data_root, args.region, "train", stats)
    ds.ids = ds.ids[:8]
    val = AfricaCropDataset(args.data_root, args.region, "val", stats)
    val.ids = val.ids[:4]
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=False,
                                         collate_fn=africa_collate)
    vloader = torch.utils.data.DataLoader(val, batch_size=4, shuffle=False,
                                          collate_fn=africa_collate)

    config = {
        "model_type": args.model_type, "num_classes": NUM_CLASSES[args.region],
        "frame_chunk_size": 4, "checkpoint_spatial": False,
    }
    model = build_model(config).to(device)
    n_params = sum(x.numel() for x in model.parameters())
    print(f"[smoke] params={n_params:,}")

    w = class_weights(args.region, NUM_CLASSES[args.region], "inv_sqrt")
    loss_fn = torch.nn.CrossEntropyLoss(weight=w.to(device) if w is not None else None,
                                        ignore_index=IGNORE_INDEX)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    batch = move_batch(next(iter(loader)), device)
    print(f"[smoke] batch s1={tuple(batch['s1'].shape)} s2={tuple(batch['s2'].shape)} "
          f"label={tuple(batch['label'].shape)} mask_s1={batch['mask_s1'].sum(1).tolist()} "
          f"mask_s2={batch['mask_s2'].sum(1).tolist()}")
    labels = batch["label"]
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        logits = model(batch)["logits"]
        loss = loss_fn(logits.float(), labels)
        loss.backward()
        opt.step()
        print(f"[smoke] step={step} logits={tuple(logits.shape)} loss={float(loss):.4f}")
        assert logits.shape[1] == NUM_CLASSES[args.region]
        assert torch.isfinite(loss), "loss 非有限值"

    metrics = evaluate(model, vloader, device, NUM_CLASSES[args.region], amp=False)
    print(f"[smoke] eval(4 val samples): mIoU={100*metrics['miou']:.2f} "
          f"OA={100*metrics['oa']:.2f} classes_averaged={metrics['classes_averaged']}")
    print("[smoke] OK")


def _quick_stats(data_root, region, limit):
    import csv
    import numpy as np
    from ghana_baseline.constants import PREFIX, SPLIT_IDS
    ids = []
    with open(os.path.join(data_root, region, "list_eval_partition.csv")) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if int(row[2]) == SPLIT_IDS["train"]:
                ids.append(row[1])
    ids = ids[:min(limit, 30)]
    acc = {}
    for m in ("s1", "s2"):
        vals = []
        for sid in ids:
            with np.load(os.path.join(data_root, region, "npy", f"{PREFIX[region]}{sid}.npz")) as z:
                arr = np.asarray(z[m], dtype=np.float64)
                vals.append(arr.reshape(arr.shape[0], -1))
        flat = np.concatenate(vals, axis=1)
        acc[m] = {"mean": flat.mean(1).tolist(), "std": np.maximum(flat.std(1), 1e-6).tolist()}
    return acc


if __name__ == "__main__":
    main()
