#!/usr/bin/env bash
set -euo pipefail
case_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$case_dir/../../.." && pwd)
python="$root/.venv/bin/python"
if [[ ${1:-} == --check ]]; then
    exec "$python" -m py_compile "$case_dir/run.py"
fi
backend=${1:-auto}
if [[ $# -gt 0 ]]; then shift; fi
source "$root/scripts/env.sh" >/dev/null 2>&1 || true
PYTHONPATH="$root" exec "$python" "$case_dir/run.py" --backend "$backend" "$@"
