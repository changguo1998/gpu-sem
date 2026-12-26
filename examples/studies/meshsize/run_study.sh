#!/bin/bash
# Mesh-size study driver: run the fullspace18/20/22/24/28 pipelines (skip
# internal stage 5), then run the fixed-receiver comparison for all five cases.
#
# Everything is kept per-case: model.h5, config.h5, output/,
# plus logs in examples/studies/meshsize/results/.
set -uo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || {
	echo "ERROR: failed to resolve meshsize script directory" >&2
	exit 1
}
PROJ="$(cd -- "$HERE/../../.." && pwd -P)" || {
	echo "ERROR: failed to resolve project root from $HERE" >&2
	exit 1
}
MESH="$HERE"
HISTORICAL_RES="$MESH/results"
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

resolve_validated_case_dir() { # $1 = 18|20|22|24|28
	local g="$1"
	case "$g" in
	18 | 20 | 22 | 24 | 28) ;;
	*)
		echo "ERROR: invalid meshsize grid id: '$g'" >&2
		return 1
		;;
	esac
	local candidate="$MESH/fullspace$g"
	if [ -L "$candidate" ] || [ ! -d "$candidate" ] || [ ! -O "$candidate" ]; then
		echo "ERROR: missing, symlinked, or unowned case directory: $candidate" >&2
		return 1
	fi
	local case_phys
	case_phys="$(cd -- "$candidate" 2>/dev/null && pwd -P)" || {
		echo "ERROR: failed to enter case directory: $candidate" >&2
		return 1
	}
	if [ "$(dirname -- "$case_phys")" != "$MESH" ] ||
		[ "$(basename -- "$case_phys")" != "fullspace$g" ] ||
		[ ! -f "$case_phys/compare.sh" ]; then
		echo "ERROR: validated case directory check failed: $case_phys" >&2
		return 1
	fi
	printf '%s\n' "$case_phys"
}

safe_clean_case_output() { # $1 = validated physical case_dir
	local case_dir="$1"
	local out_path="$case_dir/output"
	if [ -L "$out_path" ]; then
		echo "ERROR: refusing to remove symlink output path: $out_path" >&2
		return 1
	fi
	if [ -e "$out_path" ]; then
		if [ ! -d "$out_path" ] || [ ! -O "$out_path" ]; then
			echo "ERROR: refusing to remove non-directory or unowned output path: $out_path" >&2
			return 1
		fi
		local parent_phys
		parent_phys="$(cd -- "$(dirname -- "$out_path")" 2>/dev/null && pwd -P)" || {
			echo "ERROR: failed to verify output parent directory: $out_path" >&2
			return 1
		}
		if [ "$parent_phys" != "$case_dir" ]; then
			echo "ERROR: output parent mismatch for $out_path" >&2
			return 1
		fi
		if ! rm -rf -- "$out_path" || [ -e "$out_path" ] || [ -L "$out_path" ]; then
			echo "ERROR: failed to clean output directory: $out_path" >&2
			return 1
		fi
	fi
	return 0
}

run_case() { # $1 = 18|20|22|24|28
	local g="$1"
	local case_dir
	if ! case_dir="$(resolve_validated_case_dir "$g")"; then
		exit 1
	fi
	echo "======== fullspace$g pipeline ========"
	if ! safe_clean_case_output "$case_dir"; then
		exit 1
	fi
	if ! (cd -- "$case_dir"); then
		echo "ERROR: failed to enter case directory: $case_dir" >&2
		exit 1
	fi
	CAP_GB=64
	(
		cd -- "$case_dir" || exit 1
		SEM_SKIP_STAGE6=1 SEM_MEM_LIMIT_GB=$CAP_GB bash "$case_dir/compare.sh"
	) >"$RES/compare.$g.log" 2>&1 &
	local cpid=$!
	local peak_file="$RES/peak.$g.txt"
	if [ -e "$peak_file" ] && [ -d "$HISTORICAL_RES" ] &&
		[ "$(cd "$RES" && pwd -P)" = "$(cd "$HISTORICAL_RES" && pwd -P)" ] &&
		[ "${SEM_OVERWRITE_PEAK:-0}" != "1" ]; then
		peak_file="$RES/peak.runtime.$g.txt"
	fi
	python3 - "$cpid" "$peak_file" <<'PYEOF' &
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
	local mpid=$!
	wait "$cpid"
	local compare_rc=$?
	wait "$mpid" 2>/dev/null || true
	echo "  compare.sh rc=${compare_rc}"
	if [ "${compare_rc}" -ne 0 ]; then
		FAILURES=$((FAILURES + 1))
		return "${compare_rc}"
	fi
	local n_records
	n_records=$(find "$case_dir/output" -maxdepth 1 -type f -name 'record_0_*.h5' 2>/dev/null | wc -l)
	if [ "$n_records" -lt 1 ]; then
		echo "ABORT: no record_0_*.h5 written for grid $g — refusing analytical compare" >&2
		FAILURES=$((FAILURES + 1))
		return 1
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
	local case_dir
	if ! case_dir="$(resolve_validated_case_dir "$g")"; then
		exit 1
	fi
	echo "======== fullspace$g fixed-receiver comparison ========"
	(
		cd -- "$case_dir" || exit 1
		"$PROJ/.venv/bin/python" "$PROJ/examples/_shared/analytical_compare.py" "$case_dir/output/" \
			--fullspace --fixed-receivers "$MESH/receivers_fixed.npy"
	) >"$RES/stage6_fixed.$g.log" 2>&1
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
