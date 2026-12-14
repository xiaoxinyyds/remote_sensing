#!/usr/bin/env python
"""单独构建某区域的训练划分归一化统计（train-only）。

用法:
  python tools/build_stats.py --region ghana \
      --data-root /path/to/africa_crop_type_mapping_v1.0 --out stats_ghana.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from ghana_baseline.normalization import build_train_stats  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--region", required=True, choices=["ghana", "southsudan"])
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    stats = build_train_stats(args.data_root, args.region)
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=1)
    print(f"saved {args.out}: s1 mean={stats['s1']['mean']}")
    print(f"                  s2 mean={stats['s2']['mean']}")


if __name__ == "__main__":
    main()
