#!/usr/bin/env bash
set -eo pipefail
case_dir=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "$case_dir/../../.." && pwd -P)
if [[ ${1:-} == --check ]]; then
    exec "${CXX:-c++}" -std=c++17 -fsyntax-only -I"$root/preprocess/include" "$case_dir/config_user.cpp"
fi
source "$root/scripts/env.sh"

if [[ -n ${SEM_PERIODIC_WORK_PARENT:-} ]]; then
    if [[ -L "$SEM_PERIODIC_WORK_PARENT" || ! -d "$SEM_PERIODIC_WORK_PARENT" || ! -O "$SEM_PERIODIC_WORK_PARENT" ]]; then
        echo "ERROR: invalid or unowned SEM_PERIODIC_WORK_PARENT: $SEM_PERIODIC_WORK_PARENT" >&2
        exit 1
    fi
    work_parent=$(cd "$SEM_PERIODIC_WORK_PARENT" && pwd -P)
else
    mkdir -p "$root/tmp"
    if [[ -L "$root/tmp" || ! -d "$root/tmp" ]]; then
        echo "ERROR: invalid tmp directory: $root/tmp" >&2
        exit 1
    fi
    work_parent=$(cd "$root/tmp" && pwd -P)
fi

is_valid_owned_work_dir() {
    local candidate="$1"
    [[ -n "$candidate" && ! -L "$candidate" && -d "$candidate" && -O "$candidate" ]] || return 1
    local parent base parent_phys
    parent=$(dirname -- "$candidate")
    base=$(basename -- "$candidate")
    [[ "$base" =~ ^periodic\.[A-Za-z0-9]{8}$ ]] || return 1
    parent_phys=$(cd "$parent" 2>/dev/null && pwd -P) || return 1
    [[ "$parent_phys" == "$work_parent" ]] || return 1
    return 0
}

is_smoke=false
if [[ ${1:-} == --smoke ]]; then
    is_smoke=true
fi

owned_work=""

remove_owned_work() {
    if [[ -n "$owned_work" ]]; then
        if is_valid_owned_work_dir "$owned_work"; then
            rm -rf -- "$owned_work"
        fi
        owned_work=""
    fi
}

on_exit() {
    local status=$?
    trap - EXIT INT TERM HUP
    if [[ $status -ne 0 || $is_smoke == true ]]; then
        remove_owned_work
    fi
    exit "$status"
}

on_signal() {
    local code="$1"
    trap - EXIT INT TERM HUP
    remove_owned_work
    exit "$code"
}

trap on_exit EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP

raw_work=$(mktemp -d "$work_parent/periodic.XXXXXXXX")
if ! is_valid_owned_work_dir "$raw_work"; then
    echo "ERROR: failed to create validated periodic work directory" >&2
    exit 1
fi
owned_work="$raw_work"

echo "Output: $owned_work"
cd "$owned_work"
"${CXX:-c++}" -std=c++17 -I"$root/preprocess/include" "$case_dir/config_user.cpp" -o parameters
if [[ ${1:-} == --smoke ]]; then
    if [[ -z ${SEM_BIN_DIR:-} && -d "$root/bin-debug-fp64" ]]; then
        export SEM_BIN_DIR="$root/bin-debug-fp64"
    fi
    PYTHONPATH="$root" python "$case_dir/check.py" --smoke
    exit 0
fi
PYTHONPATH="$root" python "$case_dir/run.py" "$@"
