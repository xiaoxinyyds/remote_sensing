#!/usr/bin/env bash
set -euo pipefail
PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
"${PYTHON:-$PROJECT/.venv/bin/python}" "$PROJECT/server/control.py" status "$@"
