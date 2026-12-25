#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
export SEM_BIN_DIR="${SEM_BIN_DIR:-$PWD/bin-fp64}" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp/refine
for wave in P S; do
    for elements in 8 12 16 24; do
        for interval in 0.005 0.0025 0.00125; do
            key=${wave}${elements}_${interval}
            log=tmp/refine/$key.log
            echo "Starting $key"
            bash examples/verification/periodic/forward.sh --backend cuda --wave "$wave" \
                --elements "$elements" --dt "$interval" --duration 15 >"$log" 2>&1
            work=$(sed -n "s/^Output: //p" "$log")
            [[ "$work" == "$PWD"/tmp/periodic.???????? ]]
            .venv/bin/python results/refinement/space.py "$work" "$key"
            rm -r -- "$work"
        done
    done
done
.venv/bin/python results/refinement/space.py
