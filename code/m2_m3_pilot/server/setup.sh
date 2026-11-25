#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python3}"
if [[ ! -x .venv/bin/python ]]; then
  "$PYTHON" -m venv --system-site-packages .venv
fi
.venv/bin/python - <<'PY'
import sys
try:
    import torch, numpy
except ImportError as exc:
    raise SystemExit('请先选用已安装 CUDA 版 PyTorch 的服务器镜像。环境中需要 torch>=2.7 和 numpy>=1.26；本脚本不猜测CUDA安装版本。') from exc
version=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])
if version < (2,7):
    raise SystemExit('当前PyTorch过旧，请使用2.7或更新的CUDA镜像。')
if not torch.cuda.is_available():
    raise SystemExit('CUDA不可用。请确认租的是GPU实例且驱动、PyTorch CUDA镜像匹配。')
print('Python:',sys.version.split()[0])
print('PyTorch:',torch.__version__,'NumPy:',numpy.__version__)
print('GPU:',torch.cuda.get_device_name(0))
print('实际显存GiB:',round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
print('环境检查通过。下一步先检查数据和运行显存预检，再启动正式训练。')
PY
