#!/usr/bin/env python
"""用已训练的 checkpoint 在指定划分上评估一次。

用法:
  python evaluate.py --run-dir outputs/ghana_late_fusion_20261210_xxxxxx \
      --split test --data-root /path/to/africa_crop_type_mapping_v1.0
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from ghana_baseline.dataset import AfricaCropDataset  # noqa: E402
from ghana_baseline.collate import africa_collate  # noqa: E402
from ghana_baseline.engine import evaluate  # noqa: E402
from ghana_baseline.models import build_model  # noqa: E402
from ghana_baseline.normalization import load_or_build_stats  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--ckpt", default="best.pt", help="run-dir 内的 checkpoint 名")
    p.add_argument("--data-root", default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    with open(os.path.join(args.run_dir, "config.json")) as f:
        config = json.load(f)
    if args.data_root is not None:
        config["data_root"] = args.data_root
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    stats = load_or_build_stats(config["data_root"], config["region"],
                                os.path.join(args.run_dir, "train_stats.json"))
    ds = AfricaCropDataset(config["data_root"], config["region"], args.split, stats)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size or int(config.get("eval_batch_size", config["batch_size"])),
        shuffle=False, num_workers=2, collate_fn=africa_collate,
        pin_memory=device.type == "cuda")

    model = build_model(config).to(device)
    ckpt = torch.load(os.path.join(args.run_dir, args.ckpt), map_location=device,
                      weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    metrics = evaluate(model, loader, device, config["num_classes"],
                       bool(config.get("amp", True)))

    out = {
        "run_dir": args.run_dir, "ckpt": args.ckpt, "split": args.split,
        "num_samples": len(ds), "metrics": metrics,
        "evaluated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    path = os.path.join(args.run_dir, f"eval_{args.split}_{os.path.splitext(args.ckpt)[0]}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"mIoU={100*metrics['miou']:.2f} OA={100*metrics['oa']:.2f} "
          f"macroF1={100*metrics['macro_f1']:.2f} -> {path}")


if __name__ == "__main__":
    main()
