#!/usr/bin/env bash
# Publish committed files only. A failed transfer is retried on the next pass.
set -euo pipefail
cd "$(dirname "$0")/.."
RUN_ROOT=$(cd .. && pwd)
RUN_NAME=${RUN_NAME:-ghana_late_fusion_seed1_a10}
OUTPUT="$RUN_ROOT/results/$RUN_NAME"
DESTINATION="${OSS_RESULTS_URI:?Set OSS_RESULTS_URI to your OSS results prefix}"
DESTINATION="${DESTINATION%/}/$RUN_NAME/"
CLIENT="$RUN_ROOT/bin/ossutil"
mkdir -p "$OUTPUT" "$RUN_ROOT/logs"
exec 8>"$RUN_ROOT/$RUN_NAME.backup.lock"
flock -n 8 || exit 1
failures=0
while true; do
    complete=false
    if [[ -s "$OUTPUT/test_results.json" ]]; then
        complete=true
    fi
    if "$CLIENT" cp -r -u "$OUTPUT/" "$DESTINATION" --exclude '*.tmp' --disable-ignore-error \
            --output-dir="$RUN_ROOT/logs/oss-report" > "$RUN_ROOT/logs/oss-last.log" 2>&1; then
        failures=0
        echo "$(date --iso-8601=seconds) synced $DESTINATION complete=$complete"
        if [[ "$complete" == true ]]; then exit 0; fi
    else
        failures=$((failures + 1))
        echo "$(date --iso-8601=seconds) sync failed, consecutive_failures=$failures" >&2
        if (( failures >= 8 )); then exit 1; fi
    fi
    sleep 60
done
