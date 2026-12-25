#!/bin/bash
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$CASE_DIR/../../.." && pwd)"
BIN="${PROJECT_ROOT}/bin"
MEMLIMIT="${PROJECT_ROOT}/scripts/with_mem_limit.sh"
MEMORY_LIMIT_GB="${SEM_MEM_LIMIT_GB:-60}"

source "${PROJECT_ROOT}/scripts/env.sh" >/dev/null 2>&1 || true

echo "=== Expanded full-space: 28 km, 28^3, 1 Hz ==="
cd "${CASE_DIR}"
PYTHONPATH="${PROJECT_ROOT}" python3 mesh_gen.py

cmake -S "${PROJECT_ROOT}" -B "${PROJECT_ROOT}/build" \
    -DSEM_DEVICE_BACKEND=CPU \
    -DSEM_USER_CONFIG="${CASE_DIR}/config_user_fullspace.cpp" \
    >/dev/null 2>&1
cmake --build "${PROJECT_ROOT}/build" --target sem_preprocess -j"$(nproc)" >/dev/null 2>&1

export PYTHONPATH="${PROJECT_ROOT}"
"${PROJECT_ROOT}/.venv/bin/python" -m preprocess
python3 "${PROJECT_ROOT}/examples/_shared/check_sem_consistency.py" "${CASE_DIR}"

rm -rf output
mkdir -p output
echo "=== CUDA forward ==="
"${MEMLIMIT}" "${MEMORY_LIMIT_GB}" -- "${BIN}/sem_solver_elastic_cuda" --output-dir output

[ -f output/wavefield_map_0.h5 ] || {
    echo "FAIL: output/wavefield_map_0.h5 missing"
    exit 1
}
n_records=$(find output -maxdepth 1 -type f -name 'record_0_*.h5' | wc -l)
if [ "${n_records}" -lt 1 ]; then
    echo "FAIL: no record_0_*.h5 files in output/"
    exit 1
fi

python3 "${PROJECT_ROOT}/examples/_shared/analytical_compare.py" output/ --fullspace
