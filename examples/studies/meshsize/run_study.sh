#!/bin/bash
# Mesh-size study driver: run the fullspace18/20/22/24/28 pipelines (skip
# internal stage 5), then run the fixed-receiver comparison for all five cases.
#
# Everything is kept per-case: model.h5, config.h5, output/,
# plus logs in examples/studies/meshsize/results/.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$HERE/../../.." && pwd)"
MESH="$HERE"
RES="$MESH/results"
mkdir -p "$RES"

run_case() { # $1 = 18|20|22|24|28
	local g="$1"
	local case="$MESH/fullspace$g"
	echo "======== fullspace$g pipeline ========"
	cd "$case"
	CAP_GB=64
	SEM_SKIP_STAGE6=1 SEM_MEM_LIMIT_GB=$CAP_GB bash compare.sh >"$RES/compare.$g.log" 2>&1 &
	local cpid=$!
	python3 - "$cpid" "$RES/peak.$g.txt" <<'PYEOF' &
import os, sys, subprocess, time

def tree_sum(root_pid):
    try:
        out = subprocess.check_output(["ps", "-eo", "pid=,ppid=,rss="]).decode().splitlines()
    except Exception:
        return 0
    pars, rss = {}, {}
    for ln in out:
        x = ln.split()
        if len(x) < 3:
            continue
        pars[int(x[0])] = int(x[1]); rss[int(x[0])] = int(x[2])
    tot, seen, fr = 0, set(), [root_pid]
    while fr:
        c = fr.pop()
        if c in seen:
            continue
        seen.add(c); tot += rss.get(c, 0)
        fr.extend(a for a, b in pars.items() if b == c)
    return tot

pid = int(sys.argv[1])
peak = 0
while os.path.exists(f"/proc/{pid}"):
    s = tree_sum(pid)
    if s > peak:
        peak = s
    time.sleep(0.5)
with open(sys.argv[2], "w") as f:
    f.write(f"PEAK_RSS_MB={peak/1024:.1f}")
PYEOF
	wait "$cpid"
	local compare_rc=$?
	echo "  compare.sh rc=${compare_rc}"
	if [ "${compare_rc}" -ne 0 ]; then
		FAILURES=$((FAILURES + 1))
		return "${compare_rc}"
	fi
	stage6_fixed "$g"
	local stage6_rc=$?
	if [ "${stage6_rc}" -ne 0 ]; then
		FAILURES=$((FAILURES + 1))
		return "${stage6_rc}"
	fi
	return 0
}

stage6_fixed() { # $1 = 18|20|22|24|28; case dir must have output/
	local g="$1"
	local case="$MESH/fullspace$g"
	echo "======== fullspace$g fixed-receiver comparison ========"
	cd "$case"
	"$PROJ/.venv/bin/python" "$PROJ/examples/_shared/analytical_compare.py" output/ \
		--fullspace --fixed-receivers "$MESH/receivers_fixed.npy" \
		>"$RES/stage6_fixed.$g.log" 2>&1
	local stage_rc=$?
	echo "  rc=${stage_rc} -> $RES/stage6_fixed.$g.log"
	return "${stage_rc}"
}

FAILURES=0
for g in 18 20 22 24 28; do
	echo "######## fullspace$g ########"
	run_case "$g" || true
done

if [ "${FAILURES}" -gt 0 ]; then
	echo "FAILED: ${FAILURES} meshsize grid(s) failed" >&2
	exit 1
fi
echo "ALL DONE"
