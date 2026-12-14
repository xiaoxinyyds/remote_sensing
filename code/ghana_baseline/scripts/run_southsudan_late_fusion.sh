#!/usr/bin/env bash
# South Sudan S1+S2 Late Fusion baseline（正式运行，四作物口径）
# 用法: bash scripts/run_southsudan_late_fusion.sh /path/to/africa_crop_type_mapping_v1.0 [run-name]
# 默认输出目录带时间戳，避免重跑覆盖；train.py 亦会在已有结果时停止（除非 --overwrite）。
set -euo pipefail
DATA_ROOT="${1:?请给出 africa_crop_type_mapping_v1.0 路径}"
cd "$(dirname "$0")/.."
RUN_NAME="${2:-southsudan_late_fusion_seed1_$(date +%Y%m%d_%H%M%S)}"
python train.py \
  --config configs/southsudan_late_fusion.json \
  --data-root "$DATA_ROOT" \
  --run-name "$RUN_NAME"
