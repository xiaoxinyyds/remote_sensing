#!/usr/bin/env bash
# Use one process per experiment. Restarting this command resumes the last commit.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ROOT=$(cd .. && pwd)
DATA_ROOT=${DATA_ROOT:-$RUN_ROOT/data/africa_crop_type_mapping_v1.0}
RUN_NAME=${RUN_NAME:-ghana_late_fusion_seed1_a10}
OUTPUT="$RUN_ROOT/results/$RUN_NAME"
export PATH="$RUN_ROOT/venv/bin:$PATH"
export GHANA_ARRAY_CACHE="$RUN_ROOT/cache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUTPUT" "$RUN_ROOT/logs"
exec 9>"$RUN_ROOT/$RUN_NAME.lock"
flock -n 9 || { echo "Instance already running for $RUN_NAME"; exit 1; }
test -s "$GHANA_ARRAY_CACHE/ready.json"
test -s "$GHANA_ARRAY_CACHE/train_stats.json"
if [[ -f "$OUTPUT/train_stats.json" ]]; then
    cmp "$GHANA_ARRAY_CACHE/train_stats.json" "$OUTPUT/train_stats.json"
else
    cp "$GHANA_ARRAY_CACHE/train_stats.json" "$OUTPUT/train_stats.json.tmp"
    mv "$OUTPUT/train_stats.json.tmp" "$OUTPUT/train_stats.json"
fi
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise RuntimeError("GPU unavailable, check NVIDIA driver")
print(torch.__version__, torch.cuda.get_device_name(0))
PY
options=()
if [[ -s "$OUTPUT/last.pt" ]]; then
    options+=(--resume)
fi
exec python -u train.py --config configs/ghana_late_fusion_a10.json \
    --data-root "$DATA_ROOT" --output-root "$RUN_ROOT/results" \
    --run-name "$RUN_NAME" "${options[@]}"
