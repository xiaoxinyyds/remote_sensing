#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
PYTHON_BIN="${PYTHON_BIN:-python}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3,10), "Python >=3.10 is required"'
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON_BIN" -m venv --system-site-packages .venv
fi
if [[ "${1:-}" == "--install-torch" ]]; then
  .venv/bin/python -m pip install 'numpy==1.26.4'
  .venv/bin/python -m pip install 'torch==2.7.0' --index-url https://download.pytorch.org/whl/cu128
fi
.venv/bin/python - <<'PY'
import sys
try:
    import numpy, torch
except ImportError as exc:
    raise SystemExit('Missing dependencies. Run: bash server/setup.sh --install-torch') from exc
version = tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
assert version >= (2,7), 'PyTorch >=2.7 required. Run: bash server/setup.sh --install-torch'
assert torch.cuda.is_available(), 'CUDA unavailable. Check the GPU image/driver and a CUDA-enabled torch wheel.'
print('Python:', sys.version.split()[0], 'NumPy:', numpy.__version__, 'PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
print('Project environment ready. No training has started.')
PY
