#!/bin/bash
# End-to-end large half-space station validation.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${CASE_DIR}/../../.." && pwd)"

source "${PROJECT_ROOT}/scripts/env.sh" >/dev/null 2>&1 || true
BIN_DIR="${SEM_BIN_DIR:-${PROJECT_ROOT}/bin-debug}"

if [ "${SEM_REUSE_OUTPUT:-0}" != "1" ] && ! nvidia-smi >/dev/null 2>&1; then
	echo "ERROR: this large validation requires an accessible CUDA device" >&2
	exit 1
fi

cd "${CASE_DIR}"
check_preprocessed_source() {
	PYTHONPATH="${CASE_DIR}" "${PROJECT_ROOT}/.venv/bin/python" -c \
		'import h5py
import numpy as np
import config
expected_z = 0.0 if config.source_z_m is None else config.source_z_m
expected = np.array([config.source_x_m, config.source_y_m, expected_z])
with h5py.File("config.h5", "r") as config_file:
    source = config_file["source"].attrs
    actual = np.array([source["x"], source["y"], source["z"]])
if not np.allclose(actual, expected):
    raise SystemExit(f"ERROR: preprocessed source {actual} does not match config.py {expected}")'
}

if [ "${SEM_REUSE_OUTPUT:-0}" = "1" ]; then
	test -f model.h5
	test -f config.h5
	test -d partitions
	check_preprocessed_source
	test -f output/stations.h5
	rm -f lamb_reference.npz lamb_comparison.npz log/lamb_distance_depth.csv
elif [ "${SEM_REUSE_PREPROCESSED:-0}" = "1" ]; then
	test -f model.h5
	test -f config.h5
	test -d partitions
	check_preprocessed_source
	rm -rf output lamb_reference.npz lamb_comparison.npz log/lamb_distance_depth.csv
else
	rm -rf model.h5 config.h5 partitions log output lamb_reference.npz lamb_comparison.npz \
		log/lamb_distance_depth.csv
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" mesh_gen.py
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" -m preprocess
fi

if [ "${SEM_REUSE_OUTPUT:-0}" != "1" ]; then
	echo "=== CUDA forward ==="
	mkdir -p output
	"${BIN_DIR}/sem_solver_elastic_cuda" --output-dir output
fi

test -f output/stations.h5

echo "=== Lamb comparison across distance and depth ==="
"${PROJECT_ROOT}/.venv/bin/python" compare_grid.py
