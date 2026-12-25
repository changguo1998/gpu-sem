#!/usr/bin/env bash
set -euo pipefail
case_dir=$(cd "$1" && pwd)
shift
examples=$(cd "$(dirname "$0")/.." && pwd)
root=$(dirname "$examples")
bench="$examples/verification"
python="$root/.venv/bin/python"
backend=${1:-cpu}
case "$backend" in
    cpu | --check) suffix=mpi ;;
    cuda) suffix=cuda ;;
    *)
        echo "Usage: forward.sh [cpu|cuda|--check]" >&2
        exit 2
        ;;
esac
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
name=$(basename "$case_dir")
physics=(elastic)
case "$name" in
    finite-q-p | finite-q-s | finite-q-coupled) physics+=(viscoelastic) ;;
    loh3) physics=(viscoelastic) ;;
esac

if [[ $backend == --check ]]; then
    mkdir -p "$root/tmp"
    work=$(mktemp -d "$root/tmp/forward.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
else
    for mode in "${physics[@]}"; do
        solver="${SEM_BIN_DIR:-$root/bin-debug}/sem_solver_${mode}_$suffix"
        if [[ ! -x $solver ]]; then
            echo "Missing solver: $solver" >&2
            exit 1
        fi
    done
    work="$case_dir/build-forward-$backend"
    mkdir "$work"
fi

prepare_config() {
    if [[ -f $case_dir/config.py ]]; then
        cp "$case_dir/config.py" config.py
        if [[ -f $case_dir/mesh_gen.py ]]; then
            mesh="$case_dir/mesh_gen.py"
        else
            mesh="$examples/_shared/mesh_gen.py"
        fi
        if [[ ($name == finite-q-s || $name == finite-q-coupled) && $mode == elastic ]]; then
            printf '\nq_mu = q_kappa = None\n' >> config.py
        fi
    else
        local flags=()
        if [[ $name == loh3 ]]; then flags+=(-DLOH3); fi
        if [[ $name == finite-q-p && $mode == viscoelastic ]]; then flags+=(-DBULK_LOSS); fi
        "${CXX:-c++}" -std=c++17 -I"$root/preprocess/include" -I"$case_dir" \
            "${flags[@]}" "$bench/export_config.cpp" -o export_config
        ./export_config > config.py
        mesh="$examples/_shared/mesh_gen.py"
    fi
    test -f "$mesh"
    ranks=$("$python" -c 'from preprocess.config_loader import load_config; print(load_config("config.py").n_ranks)')
}

for mode in "${physics[@]}"; do
    solver="${SEM_BIN_DIR:-$root/bin-debug}/sem_solver_${mode}_$suffix"
    mkdir "$work/$mode"
    cd "$work/$mode"
    prepare_config
    echo "$name $mode ranks=$ranks"
    if [[ $backend == --check ]]; then continue; fi
    "$python" -c 'import config, runpy, sys; runpy.run_path(sys.argv[1], run_name="__main__")' "$mesh"
    "$python" -m preprocess
    mkdir -p log output
    if [[ $backend == cpu ]]; then
        mpirun -n "$ranks" "$solver" --output-dir output
    else
        "$solver" --output-dir output
    fi
    compgen -G "output/record_*.h5" > /dev/null || test -f "output/stations.h5" || exit 1
done
