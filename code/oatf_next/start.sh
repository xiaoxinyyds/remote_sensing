#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
P="${PYTHON:-python}"
"$P" -c "import sys, torch; assert sys.version_info >= (3,11), 'Use Python 3.11+'; assert tuple(map(int,torch.__version__.split('.')[:2])) >= (2,7) and torch.cuda.is_available(), 'Select a CUDA PyTorch 2.7+ environment first'; print(torch.__version__, torch.cuda.get_device_name(0))"
if ! "$P" -c "import numpy,zstandard" >/dev/null 2>&1; then
  "$P" -m pip install -r server-requirements.txt
fi
exec "$P" -B -u run.py train "$@"
