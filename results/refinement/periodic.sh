#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/../.."
root_dir=$(pwd -P)
export SEM_BIN_DIR="${SEM_BIN_DIR:-$root_dir/bin-fp64}" OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp
if [[ -L tmp || ! -d tmp ]]; then
    echo "ERROR: invalid tmp directory: $root_dir/tmp" >&2
    exit 1
fi
tmp_root=$(cd tmp && pwd -P)

is_valid_owned_child_dir() {
    local candidate="$1"
    local expected_parent="$2"
    local name_regex="$3"
    [[ -n "$candidate" && ! -L "$candidate" && -d "$candidate" && -O "$candidate" ]] || return 1
    local parent base parent_phys
    parent=$(dirname -- "$candidate")
    base=$(basename -- "$candidate")
    [[ "$base" =~ ^${name_regex}$ ]] || return 1
    parent_phys=$(cd "$parent" 2>/dev/null && pwd -P) || return 1
    [[ "$parent_phys" == "$expected_parent" ]] || return 1
    return 0
}

safe_remove_child_dir() {
    local candidate="$1"
    local expected_parent="$2"
    local name_regex="$3"
    [[ -n "$candidate" ]] || return 0
    if is_valid_owned_child_dir "$candidate" "$expected_parent" "$name_regex"; then
        rm -rf -- "$candidate"
    fi
}

resolve_step_work_dir() {
    local step_parent="$1"
    local log_file="$2"
    local -a entries=()
    local entry
    for entry in "$step_parent"/* "$step_parent"/.[!.]* "$step_parent"/..?*; do
        [[ -e "$entry" || -L "$entry" ]] || continue
        entries+=("$entry")
    done
    (( ${#entries[@]} == 1 )) || return 1
    local candidate="${entries[0]}"
    is_valid_owned_child_dir "$candidate" "$step_parent" 'periodic\.[A-Za-z0-9]{8}' || return 1
    local candidate_phys
    candidate_phys=$(cd "$candidate" 2>/dev/null && pwd -P) || return 1

    if [[ -f "$log_file" ]]; then
        local -a matches=()
        mapfile -t matches < <(sed -n 's/^Output: //p' "$log_file")
        (( ${#matches[@]} == 1 )) || return 1
        local logged="${matches[0]}"
        [[ -n "$logged" && ! -L "$logged" && -d "$logged" ]] || return 1
        local logged_phys
        logged_phys=$(cd "$logged" 2>/dev/null && pwd -P) || return 1
        [[ "$logged_phys" == "$candidate_phys" ]] || return 1
    fi
    printf '%s\n' "$candidate_phys"
}

owned_run_dir=""
owned_lock_dir=""

cleanup_all() {
    if [[ -n "$owned_lock_dir" ]]; then
        rmdir -- "$owned_lock_dir" 2>/dev/null || true
        owned_lock_dir=""
    fi
    if [[ -n "$owned_run_dir" ]]; then
        safe_remove_child_dir "$owned_run_dir" "$tmp_root" 'refine_suite\.[A-Za-z0-9]{8}'
        owned_run_dir=""
    fi
}

on_exit() {
    local status=$?
    trap - EXIT INT TERM HUP
    cleanup_all
    exit "$status"
}

on_signal() {
    local code="$1"
    trap - EXIT INT TERM HUP
    cleanup_all
    exit "$code"
}

trap on_exit EXIT
trap 'on_signal 130' INT
trap 'on_signal 143' TERM
trap 'on_signal 129' HUP

raw_run_dir=$(mktemp -d "$tmp_root/refine_suite.XXXXXXXX")
if ! is_valid_owned_child_dir "$raw_run_dir" "$tmp_root" 'refine_suite\.[A-Za-z0-9]{8}'; then
    echo "ERROR: failed to create validated temporary run directory" >&2
    exit 1
fi
owned_run_dir="$raw_run_dir"
logs_root="$owned_run_dir/logs"
runs_root="$owned_run_dir/runs"
mkdir -p "$logs_root" "$runs_root"
runs_root=$(cd "$runs_root" && pwd -P)

if [[ -n "${SEM_REFINEMENT_OUT_DIR:-}" ]]; then
    if [[ -L "$SEM_REFINEMENT_OUT_DIR" ]]; then
        echo "ERROR: refusing symlink SEM_REFINEMENT_OUT_DIR: $SEM_REFINEMENT_OUT_DIR" >&2
        exit 1
    fi
    mkdir -p -- "$SEM_REFINEMENT_OUT_DIR"
    if [[ -L "$SEM_REFINEMENT_OUT_DIR" || ! -d "$SEM_REFINEMENT_OUT_DIR" || ! -O "$SEM_REFINEMENT_OUT_DIR" ]]; then
        echo "ERROR: invalid or unowned SEM_REFINEMENT_OUT_DIR: $SEM_REFINEMENT_OUT_DIR" >&2
        exit 1
    fi
    npz_dir=$(cd -- "$SEM_REFINEMENT_OUT_DIR" && pwd -P)
    candidate_lock="$npz_dir/.refine_active.lock"
    if ! mkdir -- "$candidate_lock" 2>/dev/null; then
        echo "ERROR: another refinement run is already writing to $npz_dir" >&2
        exit 1
    fi
    owned_lock_dir="$candidate_lock"
    for existing_npz in "$npz_dir"/*.npz; do
        if [[ -e "$existing_npz" || -L "$existing_npz" ]]; then
            echo "ERROR: refusing to overwrite or mix existing refinement NPZ ($(basename -- "$existing_npz")) in $npz_dir" >&2
            exit 1
        fi
    done
else
    npz_dir="$owned_run_dir/npz"
    mkdir -p -- "$npz_dir"
fi
export SEM_REFINEMENT_OUT_DIR="$npz_dir"

for wave in P S; do
    for elements in 8 12 16 24; do
        for interval in 0.005 0.0025 0.00125; do
            key=${wave}${elements}_${interval}
            step_parent="$runs_root/$key"
            mkdir "$step_parent"
            log_file="$logs_root/$key.log"
            echo "Starting $key"
            rc=0
            SEM_PERIODIC_WORK_PARENT="$step_parent" bash examples/verification/periodic/forward.sh \
                --backend cuda --wave "$wave" --elements "$elements" --dt "$interval" --duration 15 \
                >"$log_file" 2>&1 || rc=$?
            if (( rc != 0 )); then
                cat "$log_file" >&2
                safe_remove_child_dir "$step_parent" "$runs_root" '[PS][0-9]+_[0-9.]+'
                exit "$rc"
            fi
            work_dir=""
            if ! work_dir=$(resolve_step_work_dir "$step_parent" "$log_file"); then
                cat "$log_file" >&2
                echo "ERROR: invalid or inconsistent periodic work directory for $key" >&2
                safe_remove_child_dir "$step_parent" "$runs_root" '[PS][0-9]+_[0-9.]+'
                exit 1
            fi
            rc=0
            SEM_REFINEMENT_OUT_DIR="$npz_dir" .venv/bin/python results/refinement/space.py "$work_dir" "$key" || rc=$?
            if (( rc != 0 )); then
                safe_remove_child_dir "$step_parent" "$runs_root" '[PS][0-9]+_[0-9.]+'
                exit "$rc"
            fi
            safe_remove_child_dir "$step_parent" "$runs_root" '[PS][0-9]+_[0-9.]+'
        done
    done
done
rc=0
SEM_REFINEMENT_OUT_DIR="$npz_dir" .venv/bin/python results/refinement/space.py || rc=$?
exit "$rc"
