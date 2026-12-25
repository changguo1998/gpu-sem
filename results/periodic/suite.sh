#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
export SEM_BIN_DIR="${SEM_BIN_DIR:-$PWD/bin-fp64}" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp/periodic
for wave in P S; do
    for pair in 12:0.00125 24:0.00125 48:0.00125 48:0.0025 48:0.005; do
        elements=${pair%:*}
        interval=${pair#*:}
        key=${wave}${elements}_${interval}
        if [[ -f results/periodic/manifest.csv ]] && grep -q "^$key," results/periodic/manifest.csv; then
            continue
        fi
        log=tmp/periodic/$key.log
        echo "Starting $key"
        bash examples/verification/periodic/forward.sh --backend cuda --wave "$wave" \
            --elements "$elements" --dt "$interval" --output-dt 0.5 >"$log" 2>&1
        work=$(sed -n "s/^Output: //p" "$log")
        [[ "$work" == "$PWD"/tmp/periodic.???????? ]]
        .venv/bin/python results/periodic/analyze.py "$work" "$log"
        rm -r -- "$work"
    done
done
