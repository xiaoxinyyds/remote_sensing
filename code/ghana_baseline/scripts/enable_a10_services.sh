#!/usr/bin/env bash
# Install from a prepared deployment. The external backup service is opt-in.
set -euo pipefail
if (( $# > 1 )) || [[ $# == 1 && $1 != --with-backup ]]; then
    echo "Usage: sudo bash scripts/enable_a10_services.sh [--with-backup]" >&2
    exit 2
fi
cd /opt/ghana-a10/ghana_baseline
test -x ../venv/bin/python
for file in ../cache/ready.json ../cache/train_stats.json configs/ghana_late_fusion_a10.json; do
    if [[ ! -s "$file" ]]; then
        echo "Missing $file. Check the deployment and run tools/prepare_ghana.py." >&2
        exit 1
    fi
done
units=(ghana-a10-train.service)
if [[ ${1:-} == --with-backup ]]; then
    if [[ ! -x ../bin/ossutil ]] || ! grep -Eq '^OSS_RESULTS_URI=oss://[^/[:space:]]+/[^[:space:]]+' /etc/ghana-a10.conf; then
        echo "Backup requires ../bin/ossutil and OSS_RESULTS_URI=oss://bucket/prefix in /etc/ghana-a10.conf" >&2
        exit 1
    fi
    units+=(ghana-a10-backup.service)
fi
mkdir -p ../logs ../results
for unit in "${units[@]}"; do
    install -m 0644 "scripts/$unit" "/etc/systemd/system/$unit"
done
systemctl daemon-reload
systemctl enable --now "${units[@]}"
