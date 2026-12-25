#!/usr/bin/env bash
set -eo pipefail
case_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$case_dir/../../.." && pwd)
if [[ ${1:-} == --check ]]; then
    exec "${CXX:-c++}" -std=c++17 -fsyntax-only -I"$root/preprocess/include" "$case_dir/config_user.cpp"
fi
source "$root/scripts/env.sh"
mkdir -p "$root/tmp"
work=$(mktemp -d "$root/tmp/periodic.XXXXXXXX")
echo "Output: $work"
cd "$work"
"${CXX:-c++}" -std=c++17 -I"$root/preprocess/include" "$case_dir/config_user.cpp" -o parameters
if [[ ${1:-} == --smoke ]]; then
    if [[ -z ${SEM_BIN_DIR:-} && -d "$root/bin-debug-fp64" ]]; then
        export SEM_BIN_DIR="$root/bin-debug-fp64"
    fi
    PYTHONPATH="$root" python "$case_dir/check.py" --smoke
    exit 0
fi
PYTHONPATH="$root" python "$case_dir/run.py" "$@"
