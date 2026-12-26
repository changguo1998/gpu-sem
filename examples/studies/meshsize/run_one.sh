#!/bin/bash
# run_one.sh <grid> <cap_gb> — run ONE meshsize case in the foreground.
# compare.sh (with SEM_SKIP_STAGE6=1 / SEM_MEM_LIMIT_GB), peak RSS sampler,
# then the fixed-receiver analytical comparison. Logs go to results/.
# Usage: bash run_one.sh 18 64
set -uo pipefail
if [ "$#" -lt 1 ]; then
	echo "ERROR: usage: bash run_one.sh <18|20|22|24|28> [cap_gb]" >&2
	exit 1
fi
g="$1"
case "$g" in
18 | 20 | 22 | 24 | 28) ;;
*)
	echo "ERROR: invalid meshsize grid id: '$g'" >&2
	exit 1
	;;
esac
CAP_GB="${2:-64}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || {
	echo "ERROR: failed to resolve meshsize script directory" >&2
	exit 1
}
PROJ="$(cd -- "$HERE/../../.." && pwd -P)" || {
	echo "ERROR: failed to resolve project root from $HERE" >&2
	exit 1
}
HISTORICAL_RES="$HERE/results"
RES="${SEM_MESHSIZE_RESULTS_DIR:-$PROJ/log/meshsize}"
if [ -L "$RES" ]; then
	echo "ERROR: refusing symlink results directory: $RES" >&2
	exit 1
fi
mkdir -p -- "$RES" || {
	echo "ERROR: failed to create results directory: $RES" >&2
	exit 1
}
RES="$(cd -- "$RES" && pwd -P)" || {
	echo "ERROR: failed to resolve results directory: $RES" >&2
	exit 1
}

CASE_CANDIDATE="$HERE/fullspace$g"
if [ -L "$CASE_CANDIDATE" ] || [ ! -d "$CASE_CANDIDATE" ] || [ ! -O "$CASE_CANDIDATE" ]; then
	echo "ERROR: missing, symlinked, or unowned case directory: $CASE_CANDIDATE" >&2
	exit 1
fi
CASE_DIR="$(cd -- "$CASE_CANDIDATE" 2>/dev/null && pwd -P)" || {
	echo "ERROR: failed to enter case directory: $CASE_CANDIDATE" >&2
	exit 1
}
if [ "$(dirname -- "$CASE_DIR")" != "$HERE" ] ||
	[ "$(basename -- "$CASE_DIR")" != "fullspace$g" ] ||
	[ ! -f "$CASE_DIR/compare.sh" ]; then
	echo "ERROR: validated case directory check failed: $CASE_DIR" >&2
	exit 1
fi

OUT_PATH="$CASE_DIR/output"
if [ -L "$OUT_PATH" ]; then
	echo "ERROR: refusing to remove symlink output path: $OUT_PATH" >&2
	exit 1
fi
if [ -e "$OUT_PATH" ]; then
	if [ ! -d "$OUT_PATH" ] || [ ! -O "$OUT_PATH" ]; then
		echo "ERROR: refusing to remove non-directory or unowned output path: $OUT_PATH" >&2
		exit 1
	fi
	if ! rm -rf -- "$OUT_PATH" || [ -e "$OUT_PATH" ] || [ -L "$OUT_PATH" ]; then
		echo "ERROR: failed to clean output directory: $OUT_PATH" >&2
		exit 1
	fi
fi

cd -- "$CASE_DIR" || {
	echo "ERROR: failed to enter case directory: $CASE_DIR" >&2
	exit 1
}

echo "======== fullspace$g pipeline (cap=${CAP_GB}G) ========"
SEM_SKIP_STAGE6=1 SEM_MEM_LIMIT_GB=$CAP_GB bash "$CASE_DIR/compare.sh" \
	>"$RES/compare.$g.log" 2>&1 &
CPID=$!

PEAK_FILE="$RES/peak.$g.txt"
if [ -e "$PEAK_FILE" ] && [ -d "$HISTORICAL_RES" ] &&
	[ "$(cd "$RES" && pwd -P)" = "$(cd "$HISTORICAL_RES" && pwd -P)" ] &&
	[ "${SEM_OVERWRITE_PEAK:-0}" != "1" ]; then
	PEAK_FILE="$RES/peak.runtime.$g.txt"
fi

python3 - "$CPID" "$PEAK_FILE" <<'PYEOF' &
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

pid = int(sys.argv[1]); peak = 0
while os.path.exists(f"/proc/{pid}"):
    s = tree_sum(pid)
    if s > peak:
        peak = s
    time.sleep(0.5)
with open(sys.argv[2], "w") as f:
    f.write(f"PEAK_RSS_MB={peak/1024:.1f}")
PYEOF
MPID=$!

wait "$CPID"
RC=$?
wait "$MPID" 2>/dev/null || true

n_records=$(find "$CASE_DIR/output" -maxdepth 1 -type f -name 'record_0_*.h5' 2>/dev/null | wc -l)
if [ "$n_records" -lt 1 ]; then
	echo "ABORT: no record_0_*.h5 written for grid $g — refusing analytical compare"
	exit 1
fi

cd -- "$HERE" || exit 1
"$PROJ/.venv/bin/python" "$PROJ/examples/_shared/analytical_compare.py" \
	"$CASE_DIR/output/" --fullspace --fixed-receivers "$HERE/receivers_fixed.npy" \
	>"$RES/stage6_fixed.$g.log" 2>&1
RC2=$?

echo "grid $g: compare.sh rc=$RC, stage6 rc=$RC2"
echo "peak: $(cat "$PEAK_FILE" 2>/dev/null)"
exit $((RC == 0 && RC2 == 0 ? 0 : 1))
