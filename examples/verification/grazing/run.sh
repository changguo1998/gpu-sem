#!/usr/bin/env bash
# Compare grazing-incidence C-PML reflections against the expanded reference domain.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPANDED_DIR="$(cd "${CASE_DIR}/../expanded" && pwd)"
PROJECT_ROOT="$(cd "${CASE_DIR}/../../.." && pwd)"
BACKEND="${1:-auto}"
if [ "${BACKEND}" = "--check" ]; then
	bash "${CASE_DIR}/forward.sh" --check
	bash "${EXPANDED_DIR}/forward.sh" --check
	exec "${PROJECT_ROOT}/.venv/bin/python" -m py_compile "${CASE_DIR}/compare_reflection.py"
fi

source "${PROJECT_ROOT}/scripts/env.sh" >/dev/null 2>&1 || true
BIN_DIR="${SEM_BIN_DIR:-${PROJECT_ROOT}/bin-debug}"

if [ "${BACKEND}" = "auto" ]; then
	if nvidia-smi >/dev/null 2>&1; then
		BACKEND="cuda"
	else
		BACKEND="cpu"
	fi
fi
if [ "${BACKEND}" != "cpu" ] && [ "${BACKEND}" != "cuda" ]; then
	echo "Usage: $0 [auto|cpu|cuda]" >&2
	exit 2
fi

mkdir -p "${PROJECT_ROOT}/tmp"
WORK_DIR="$(mktemp -d "${PROJECT_ROOT}/tmp/grazing_reflection.XXXXXXXX")"
trap 'rm -rf -- "${WORK_DIR}"' EXIT

run_case() {
	local src_dir="$1"
	local sub_name="$2"
	local run_dir="${WORK_DIR}/${sub_name}"
	mkdir -p "${run_dir}/output"
	cd "${run_dir}"
	"${CXX:-c++}" -std=c++17 -I"${PROJECT_ROOT}/preprocess/include" -I"${src_dir}" \
		"${CASE_DIR}/../export_config.cpp" -o export_config
	./export_config > config.py
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" "${PROJECT_ROOT}/examples/_shared/mesh_gen.py"
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" -m preprocess
	if [ "${BACKEND}" = "cuda" ]; then
		"${BIN_DIR}/sem_solver_elastic_cuda" --output-dir output
	else
		mpirun -n 8 "${BIN_DIR}/sem_solver_elastic_mpi" --output-dir output
	fi
}

echo "=== Running grazing (14x50x40, ${BACKEND}) ==="
run_case "${CASE_DIR}" grazing

echo "=== Running expanded reference (50x50x40, ${BACKEND}) ==="
run_case "${EXPANDED_DIR}" expanded

echo "=== Pure C-PML grazing reflection comparison ==="
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" \
	"${CASE_DIR}/compare_reflection.py" \
	"${WORK_DIR}/grazing/output" \
	"${WORK_DIR}/expanded/output"
