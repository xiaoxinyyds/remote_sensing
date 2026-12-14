#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
DATA_ROOT="${1:?Usage: bash server/preflight.sh /path/to/PASTIS-R [fold]}"
FOLD="${2:-1}"
.venv/bin/python -B -u tools/preflight_b1.py --data-root "$DATA_ROOT" --fold "$FOLD" \
  --device cuda --case worst_shape --output outputs/b1_preflight/worst_shape.json
.venv/bin/python -B -u tools/preflight_b1.py --data-root "$DATA_ROOT" --fold "$FOLD" \
  --device cuda --case real --output outputs/b1_preflight/real.json
.venv/bin/python -B tools/check_b1_preflight.py
