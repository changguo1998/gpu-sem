#!/usr/bin/env bash
set -euo pipefail
case_dir=$(cd "$(dirname "$0")" && pwd)
if [[ ${1:-cuda} == --check ]]; then
    exec "${CXX:-c++}" -std=c++17 -fsyntax-only -I"$case_dir/../../../preprocess/include" \
        "$case_dir/config_user_layer_surface.cpp"
fi
if [[ ${1:-cuda} != cuda ]]; then
    echo "CUDA required" >&2
    exit 2
fi
export SEM_BIN_DIR="${SEM_BIN_DIR:-$case_dir/../../../bin-debug}"
exec bash "$case_dir/run.sh" --forward-only
