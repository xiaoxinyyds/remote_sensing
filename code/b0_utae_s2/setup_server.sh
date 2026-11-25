#!/usr/bin/env bash
set -euo pipefail

# Dedicated project environment on Featurize's local disk. Never modify base.
# This script installs dependencies and runs tiny checks; it does not train.
readonly VENV_DIR='/home/featurize/utae-b4-a4000-env'
readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly REQUIREMENTS="${SCRIPT_DIR}/requirements-server.txt"
readonly TORCH_INDEX='https://download.pytorch.org/whl/cu128'
readonly PYG_WHEELS='https://data.pyg.org/whl/torch-2.7.0+cu128.html'

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 1
}

[[ "$(uname -s)" == 'Linux' ]] || fail 'This setup requires Linux.'
[[ "$(uname -m)" == 'x86_64' ]] || fail 'This setup requires Linux x86_64 wheels.'
[[ -f "${REQUIREMENTS}" ]] || fail "Missing ${REQUIREMENTS}"

if command -v python3.11 >/dev/null 2>&1; then
    BASE_PYTHON="$(command -v python3.11)"
elif command -v python3 >/dev/null 2>&1; then
    BASE_PYTHON="$(command -v python3)"
else
    fail 'Python 3.11 was not found. Select the existing Python 3.11 interpreter first.'
fi

# Avoid inherited user-site/PYTHONPATH packages, including base vision/audio.
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME

"${BASE_PYTHON}" - <<'PY'
import platform
import sys

if sys.version_info[:2] != (3, 11):
    raise SystemExit(
        f"Python 3.11 is required for the pinned cp311 wheels; found {sys.version}. "
        "No environment was created and no packages were installed."
    )
if platform.system() != "Linux" or platform.machine().lower() != "x86_64":
    raise SystemExit("Linux x86_64 is required.")
print("Base interpreter used only to create venv:", sys.executable)
print("Python:", sys.version.split()[0])
PY

if [[ -e "${VENV_DIR}" ]]; then
    [[ -f "${VENV_DIR}/pyvenv.cfg" && -x "${VENV_DIR}/bin/python" ]] \
        || fail "${VENV_DIR} already exists but is not a usable venv; nothing was deleted."
else
    "${BASE_PYTHON}" -m venv "${VENV_DIR}"
fi
readonly PYTHON="${VENV_DIR}/bin/python"

# Verify isolation before running any pip install, including on a rerun.
"${PYTHON}" - "${VENV_DIR}" <<'PY'
from pathlib import Path
import site
import sys

expected = Path(sys.argv[1]).resolve()
if Path(sys.prefix).resolve() != expected or sys.prefix == sys.base_prefix:
    raise SystemExit(f"Not the dedicated venv: sys.prefix={sys.prefix!r}")
if sys.version_info[:2] != (3, 11):
    raise SystemExit("The existing project venv must also use Python 3.11.")
cfg = {}
for line in (expected / "pyvenv.cfg").read_text().splitlines():
    if "=" in line:
        key, value = line.split("=", 1)
        cfg[key.strip().lower()] = value.strip().lower()
if cfg.get("include-system-site-packages") != "false":
    raise SystemExit("Refusing a venv that exposes base/system site-packages.")
if site.ENABLE_USER_SITE:
    raise SystemExit("User site-packages must be disabled.")
print("Isolated project environment:", sys.prefix)
PY

"${PYTHON}" -m pip --version

# Keep pkg_resources available for old Visdom/torchnet build scripts.
# Do this before --no-build-isolation below, and never use pip --user.
"${PYTHON}" -m pip install --index-url https://pypi.org/simple \
    'setuptools==80.9.0' 'wheel==0.45.1'

# Driver CUDA 13.3 is an upper capability, not the wheel CUDA version.
# The cu128 build supports the RTX A4000 (compute capability sm_86).
"${PYTHON}" -m pip install --index-url "${TORCH_INDEX}" \
    --only-binary=:all: 'torch==2.7.0+cu128'

# Force the matching prebuilt cp311 Linux extension; never compile from source.
"${PYTHON}" -m pip install --no-index --find-links "${PYG_WHEELS}" \
    --only-binary=:all: --no-deps 'torch-scatter==2.1.2+pt27cu128'

# Existing torch/scatter satisfy their exact pins here. No vision/audio needed.
# Disable build isolation so Visdom sees the bootstrap setuptools/pkg_resources.
"${PYTHON}" -m pip install --index-url https://pypi.org/simple \
    --no-build-isolation -r "${REQUIREMENTS}"
"${PYTHON}" -m pip check

# Tiny real GPU checks only; no dataset, model, optimizer, or training is loaded.
"${PYTHON}" - <<'PY'
from importlib.metadata import version
import torch
from torch_scatter import scatter_max

expected = {
    "torch": "2.7.0+cu128",
    "torch-scatter": "2.1.2+pt27cu128",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "geopandas": "1.1.4",
    "visdom": "0.2.4",
    "torchnet": "0.0.4",
    "setuptools": "80.9.0",
    "wheel": "0.45.1",
}
for package, wanted in expected.items():
    actual = version(package)
    print(f"{package}: {actual}")
    if actual != wanted:
        raise RuntimeError(f"{package}: expected {wanted}, found {actual}")

print("PyTorch wheel CUDA runtime:", torch.version.cuda)
print("Compiled CUDA architectures:", torch.cuda.get_arch_list())
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is unavailable; verify that this is a GPU server session.")
props = torch.cuda.get_device_properties(0)
capability = torch.cuda.get_device_capability(0)
print("GPU:", props.name)
print("GPU memory (MiB):", props.total_memory // (1024 * 1024))
print("GPU compute capability:", capability)
if capability != (8, 6):
    raise RuntimeError("This bundle targets the verified RTX A4000 (sm_86).")
if "sm_86" not in torch.cuda.get_arch_list():
    raise RuntimeError("The installed torch wheel does not include sm_86.")

device = torch.device("cuda:0")
matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
product = matrix @ matrix
torch.testing.assert_close(
    product, torch.tensor([[7.0, 10.0], [15.0, 22.0]], device=device)
)
src = torch.tensor([1.0, 3.0, 2.0, 4.0], device=device)
index = torch.tensor([0, 0, 1, 1], device=device, dtype=torch.long)
values, argmax = scatter_max(src, index, dim=0, dim_size=2)
torch.testing.assert_close(values, torch.tensor([3.0, 4.0], device=device))
torch.testing.assert_close(
    argmax, torch.tensor([1, 3], device=device, dtype=torch.long)
)
torch.cuda.synchronize()
print("CUDA matrix multiplication: PASS")
print("CUDA torch_scatter.scatter_max: PASS")
PY

printf '\nEnvironment checks passed. No training was started.\n'
printf 'Activate for later commands: source %s/bin/activate\n' "${VENV_DIR}"
