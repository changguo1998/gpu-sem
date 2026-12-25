#!/bin/bash
# run_one.sh <grid> <cap_gb> — run ONE meshsize case in the foreground.
# compare.sh (with SEM_SKIP_STAGE6=1 / SEM_MEM_LIMIT_GB), peak RSS sampler,
# then the fixed-receiver analytical comparison. Logs go to results/.
# Usage: bash run_one.sh 18 64
set -u
g="$1"
CAP_GB="${2:-64}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/fullspace$g"

echo "======== fullspace$g pipeline (cap=${CAP_GB}G) ========"
rm -rf output
SEM_SKIP_STAGE6=1 SEM_MEM_LIMIT_GB=$CAP_GB bash compare.sh \
	>../results/compare.$g.log 2>&1 &
CPID=$!

python3 - "$CPID" "../results/peak.$g.txt" <<'PYEOF' &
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

wait "$CPID"
RC=$?

n_records=$(find "$HERE/fullspace$g/output" -maxdepth 1 -type f -name 'record_0_*.h5' 2>/dev/null | wc -l)
if [ "$n_records" -lt 1 ]; then
	echo "ABORT: no record_0_*.h5 written for grid $g — refusing analytical compare"
	exit 1
fi

cd "$HERE"
"$HERE/../../../.venv/bin/python" "$HERE/../../../examples/_shared/analytical_compare.py" \
	"fullspace$g/output/" --fullspace --fixed-receivers "$HERE/receivers_fixed.npy" \
	>"$HERE/results/stage6_fixed.$g.log" 2>&1
RC2=$?

echo "grid $g: compare.sh rc=$RC, stage6 rc=$RC2"
echo "peak: $(cat "$HERE/results/peak.$g.txt" 2>/dev/null)"
exit $((RC == 0 && RC2 == 0 ? 0 : 1))
