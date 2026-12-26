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
        safe_remove_child_dir "$owned_run_dir" "$tmp_root" 'periodic_suite\.[A-Za-z0-9]{8}'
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

raw_run_dir=$(mktemp -d "$tmp_root/periodic_suite.XXXXXXXX")
if ! is_valid_owned_child_dir "$raw_run_dir" "$tmp_root" 'periodic_suite\.[A-Za-z0-9]{8}'; then
    echo "ERROR: failed to create validated temporary run directory" >&2
    exit 1
fi
owned_run_dir="$raw_run_dir"
logs_root="$owned_run_dir/logs"
runs_root="$owned_run_dir/runs"
mkdir -p "$logs_root" "$runs_root"
runs_root=$(cd "$runs_root" && pwd -P)

out_dir=""
if [[ "${SEM_PERIODIC_RESUME:-0}" == "1" ]]; then
    raw_out_dir="${SEM_PERIODIC_OUT_DIR:-$root_dir/results/periodic}"
    if [[ -L "$raw_out_dir" ]]; then
        echo "ERROR: refusing symlink SEM_PERIODIC_OUT_DIR: $raw_out_dir" >&2
        exit 1
    fi
    mkdir -p -- "$raw_out_dir"
    if [[ -L "$raw_out_dir" || ! -d "$raw_out_dir" || ! -O "$raw_out_dir" ]]; then
        echo "ERROR: invalid or unowned periodic resume directory: $raw_out_dir" >&2
        exit 1
    fi
    out_dir=$(cd -- "$raw_out_dir" && pwd -P)
else
    if [[ -n "${SEM_PERIODIC_OUT_DIR:-}" ]]; then
        raw_out_dir="$SEM_PERIODIC_OUT_DIR"
        if [[ -L "$raw_out_dir" ]]; then
            echo "ERROR: refusing symlink SEM_PERIODIC_OUT_DIR: $raw_out_dir" >&2
            exit 1
        fi
        mkdir -p -- "$raw_out_dir"
        if [[ -L "$raw_out_dir" || ! -d "$raw_out_dir" || ! -O "$raw_out_dir" ]]; then
            echo "ERROR: invalid or unowned SEM_PERIODIC_OUT_DIR: $raw_out_dir" >&2
            exit 1
        fi
        out_dir=$(cd -- "$raw_out_dir" && pwd -P)
        candidate_lock="$out_dir/.periodic_active.lock"
        if ! mkdir -- "$candidate_lock" 2>/dev/null; then
            echo "ERROR: another periodic run is already writing to $out_dir" >&2
            exit 1
        fi
        owned_lock_dir="$candidate_lock"
        for existing_csv in manifest.csv errors.csv dispersion.csv energy.csv convergence.csv; do
            if [[ -e "$out_dir/$existing_csv" || -L "$out_dir/$existing_csv" ]]; then
                echo "ERROR: refusing to overwrite or mix existing periodic CSV ($existing_csv) in $out_dir without SEM_PERIODIC_RESUME=1" >&2
                exit 1
            fi
        done
    else
        out_base_raw="${SEM_PERIODIC_OUT_BASE:-$root_dir/log/periodic}"
        if [[ -L "$out_base_raw" ]]; then
            echo "ERROR: refusing symlink SEM_PERIODIC_OUT_BASE: $out_base_raw" >&2
            exit 1
        fi
        mkdir -p -- "$out_base_raw"
        if [[ -L "$out_base_raw" || ! -d "$out_base_raw" || ! -O "$out_base_raw" ]]; then
            echo "ERROR: invalid or unowned periodic output base directory: $out_base_raw" >&2
            exit 1
        fi
        out_base=$(cd -- "$out_base_raw" && pwd -P)
        out_dir=$(mktemp -d "$out_base/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
    fi
fi
export SEM_PERIODIC_OUT_DIR="$out_dir"
echo "Results directory: $out_dir"

for wave in P S; do
    for pair in 12:0.00125 24:0.00125 48:0.00125 48:0.0025 48:0.005; do
        elements=${pair%:*}
        interval=${pair#*:}
        key=${wave}${elements}_${interval}
        if [[ "${SEM_PERIODIC_RESUME:-0}" == "1" ]] && [[ -f "$out_dir/manifest.csv" ]] && grep -q "^$key," "$out_dir/manifest.csv"; then
            continue
        fi
        step_parent="$runs_root/$key"
        mkdir "$step_parent"
        log_file="$logs_root/$key.log"
        echo "Starting $key"
        rc=0
        SEM_PERIODIC_WORK_PARENT="$step_parent" bash examples/verification/periodic/forward.sh \
            --backend cuda --wave "$wave" --elements "$elements" --dt "$interval" --output-dt 0.5 \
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
        SEM_PERIODIC_OUT_DIR="$out_dir" .venv/bin/python results/periodic/analyze.py "$work_dir" "$log_file" || rc=$?
        if (( rc != 0 )); then
            safe_remove_child_dir "$step_parent" "$runs_root" '[PS][0-9]+_[0-9.]+'
            exit "$rc"
        fi
        safe_remove_child_dir "$step_parent" "$runs_root" '[PS][0-9]+_[0-9.]+'
    done
done

rc=0
SEM_PERIODIC_OUT_DIR="$out_dir" .venv/bin/python results/periodic/report.py "$out_dir" || rc=$?
if (( rc != 0 )); then
    exit "$rc"
fi
echo "Periodic results: $out_dir"
