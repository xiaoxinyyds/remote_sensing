#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ROOT=$(cd .. && pwd)
export PATH="$RUN_ROOT/venv/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA_ROOT=${DATA_ROOT:-$RUN_ROOT/data/africa_crop_type_mapping_v1.0}
mkdir -p "$RUN_ROOT/artifacts"
unset GHANA_ARRAY_CACHE
python tools/smoke_test.py --data-root "$DATA_ROOT" --region ghana --model-type late_fusion --device cuda --stats-samples 16
echo "Waiting for validated training statistics"
for check in {1..180}; do
    [[ -f "$RUN_ROOT/cache/ready.json" ]] && break
    sleep 5
done
test -s "$RUN_ROOT/cache/ready.json"
export GHANA_ARRAY_CACHE="$RUN_ROOT/cache"
python - "$DATA_ROOT" <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, "src")
import torch
from ghana_baseline.dataset import AfricaCropDataset
cache = os.environ.pop("GHANA_ARRAY_CACHE")
stats = json.loads((Path(cache) / "train_stats.json").read_text())
raw = AfricaCropDataset(sys.argv[1], "ghana", "train", stats)
os.environ["GHANA_ARRAY_CACHE"] = cache
cached = AfricaCropDataset(sys.argv[1], "ghana", "train", stats)
for index in [0, 100, 812, 1315, 2259, raw.ids.index("001604"), raw.ids.index("001679")]:
    sample, other = raw[index], cached[index]
    assert sample["id"] == other["id"]
    for key in ("s1", "s2", "dates_s1", "dates_s2", "label"):
        assert torch.equal(sample[key], other[key]), (key, sample["id"])
print("Cache equality: 7 training tiles, all input/label tensors identical")
PY
python tools/benchmark.py --data-root "$DATA_ROOT" --config configs/ghana_late_fusion.json \
    --stats "$RUN_ROOT/cache/train_stats.json" --samples 48 \
    --cases 4:8:1,4:32:0,4:64:0,8:64:0,8:64:1,12:64:1 \
    --out "$RUN_ROOT/artifacts/benchmark.json"
