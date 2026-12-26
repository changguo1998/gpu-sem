#!/usr/bin/env bash
# End-to-end non-uniform C-PML accuracy and long-time stability verification.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${CASE_DIR}/../../.." && pwd)"
BACKEND="${1:-auto}"
if [ "${BACKEND}" = "--check" ]; then
	bash "${CASE_DIR}/forward.sh" --check
	exec "${PROJECT_ROOT}/.venv/bin/python" -m py_compile "${CASE_DIR}/verify.py"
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
WORK_DIR="$(mktemp -d "${PROJECT_ROOT}/tmp/cpml_nonuniform.XXXXXXXX")"
trap 'rm -rf -- "${WORK_DIR}"' EXIT

mkdir -p "${WORK_DIR}/output"
cd "${WORK_DIR}"
cp "${CASE_DIR}/config.py" config.py
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" "${PROJECT_ROOT}/examples/_shared/mesh_gen.py"
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" -m preprocess

echo "=== Running non-uniform C-PML forward (${BACKEND}, 20 s) ==="
if [ "${BACKEND}" = "cuda" ]; then
	"${BIN_DIR}/sem_solver_elastic_cuda" --output-dir output
else
	mpirun -n 2 "${BIN_DIR}/sem_solver_elastic_mpi" --output-dir output
fi

echo "=== Verifying non-uniform C-PML widths, accuracy, and stability ==="
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" \
	"${CASE_DIR}/verify.py" "${WORK_DIR}"
