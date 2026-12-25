#!/usr/bin/env bash
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${CASE_DIR}/../../.." && pwd)"
BUILD_DIR="${CASE_DIR}/.build"
if [[ ${1:-} == --forward-only ]]; then
    CASE_OUTPUT="${CASE_DIR}/build-forward-cuda"
    mkdir "$CASE_OUTPUT"
    BUILD_DIR="$CASE_OUTPUT/build"
    cd "$CASE_OUTPUT"
elif [[ $# -gt 0 ]]; then
    echo "Usage: run.sh [--forward-only]" >&2
    exit 2
fi
MEMORY_LIMIT_GB="${SEM_MEM_LIMIT_GB:-60}"
MEMLIMIT="${PROJECT_ROOT}/scripts/with_mem_limit.sh"

export PATH="${PROJECT_ROOT}/bin:${PATH}"
mkdir -p "${BUILD_DIR}"

compile_hdf5_tool() {
    local source_file="$1"
    local output_file="$2"
    if command -v mpicxx >/dev/null 2>&1; then
        local hdf5_flags
        hdf5_flags=$(h5c++ -show 2>/dev/null | sed 's/^[^ ]* //; s/-show //')
        # shellcheck disable=SC2086
        mpicxx -std=c++17 -O2 "${source_file}" -o "${output_file}" ${hdf5_flags}
    else
        h5c++ -std=c++17 -O2 "${source_file}" -o "${output_file}"
    fi
}

echo "=== Build pure C++ mesh generator ==="
compile_hdf5_tool "${CASE_DIR}/mesh_gen.cpp" "${BUILD_DIR}/mesh_gen"
compile_hdf5_tool "${CASE_DIR}/verify_output.cpp" "${BUILD_DIR}/verify_output"

echo "=== Build case-specific C++ preprocessor ==="
MAIN_CMAKE_CACHE="${PROJECT_ROOT}/build/CMakeCache.txt"
if [[ ${1:-} == --forward-only && -f ${PROJECT_ROOT}/build-debug/CMakeCache.txt ]]; then
    MAIN_CMAKE_CACHE="${PROJECT_ROOT}/build-debug/CMakeCache.txt"
fi
if [ ! -f "${MAIN_CMAKE_CACHE}" ]; then
	echo "ERROR: main build cache not found; run scripts/build.sh first" >&2
	exit 1
fi
EIGEN3_DIR=$(sed -n 's/^Eigen3_DIR:[^=]*=//p' "${MAIN_CMAKE_CACHE}")
EIGEN_INCLUDE_DIR="$(cd "${EIGEN3_DIR}/../../.." && pwd)/include/eigen3"
METIS_INCLUDE_DIR=$(sed -n 's/^METIS_INCLUDE_DIR:[^=]*=//p' "${MAIN_CMAKE_CACHE}")
METIS_LIBRARY=$(sed -n 's/^METIS_LIBRARY:[^=]*=//p' "${MAIN_CMAKE_CACHE}")
MPIEXEC_EXECUTABLE=$(sed -n 's/^MPIEXEC_EXECUTABLE:[^=]*=//p' "${MAIN_CMAKE_CACHE}")
cmake --fresh -S "${PROJECT_ROOT}/preprocess/cpp" -B "${BUILD_DIR}/preprocess" \
    -DSEM_USER_CONFIG="${CASE_DIR}/config_user_layer_surface.cpp" \
    -DSEM_RUNTIME_OUTPUT_DIRECTORY="${BUILD_DIR}" \
    -DEigen3_DIR="${EIGEN3_DIR}" \
    -DSEM_EIGEN_INCLUDE_DIR="${EIGEN_INCLUDE_DIR}" \
    -DMETIS_INCLUDE_DIR="${METIS_INCLUDE_DIR}" \
    -DMETIS_LIBRARY="${METIS_LIBRARY}"
cmake --build "${BUILD_DIR}/preprocess" --target sem_preprocess -j"$(nproc)"

if [[ ${1:-} != --forward-only ]]; then
    cd "${CASE_DIR}"
    rm -rf config.h5 model.h5 partitions output log restart_*.h5
fi
mkdir -p log output

echo "=== Generate layer-aligned topology in C++ ==="
"${BUILD_DIR}/mesh_gen" model.h5

echo "=== Run complete C++ preprocessing ==="
"${BUILD_DIR}/sem_preprocess" run model.h5 \
    --N 4 --cfl-safety 0.5 --nx 22 --ny 22 --n-ranks 16 \
    --pml-xmin 3 --pml-xmax 3 --pml-ymin 3 --pml-ymax 3 \
    --pml-zmin 0 --pml-zmax 3

echo "=== Run CUDA elastic solver (single 3D force vector) ==="
"${MEMLIMIT}" "${MEMORY_LIMIT_GB}" -- \
    "${SEM_BIN_DIR:-${PROJECT_ROOT}/bin}/sem_solver_elastic_cuda" --output-dir output
if [[ ${1:-} == --forward-only ]]; then exit 0; fi

"${BUILD_DIR}/verify_output" output

echo "PASS: pure C++ surface-source pipeline completed"
