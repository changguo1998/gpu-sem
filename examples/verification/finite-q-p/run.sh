#!/usr/bin/env bash
# End-to-end finite-Q_kappa longitudinal attenuation and dispersion validation.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${CASE_DIR}/../../.." && pwd)"
BACKEND="${1:-auto}"
if [ "${BACKEND}" = "--check" ]; then
	exec bash "${CASE_DIR}/forward.sh" --check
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
	echo "Usage: $0 [auto|cpu|cuda|--check]" >&2
	exit 2
fi

mkdir -p "${PROJECT_ROOT}/tmp"
WORK_DIR="$(mktemp -d "${PROJECT_ROOT}/tmp/finite_q_p.XXXXXXXX")"
trap 'rm -rf -- "${WORK_DIR}"' EXIT

cd "${WORK_DIR}"
"${CXX:-c++}" -std=c++17 -I"${PROJECT_ROOT}/preprocess/include" -I"${CASE_DIR}" \
	-DBULK_LOSS "${CASE_DIR}/../export_config.cpp" -o export_config
./export_config > config.py
N_RANKS="$("${PROJECT_ROOT}/.venv/bin/python" -c "import config; print(config.n_ranks)")"
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" "${PROJECT_ROOT}/examples/_shared/mesh_gen.py"
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" -m preprocess

run_solver() {
	local physics="$1"
	local out_dir="$2"
	rm -rf "${out_dir}"
	mkdir -p "${out_dir}"
	if [ "${BACKEND}" = "cuda" ]; then
		"${BIN_DIR}/sem_solver_${physics}_cuda" --output-dir "${out_dir}"
	else
		mpirun -n "${N_RANKS}" "${BIN_DIR}/sem_solver_${physics}_mpi" --output-dir "${out_dir}"
	fi
}

echo "=== Elastic baseline (${BACKEND}) ==="
run_solver elastic elastic_output

echo "=== Finite-Q_kappa SLS (${BACKEND}) ==="
run_solver viscoelastic viscoelastic_output

echo "=== Analytical longitudinal attenuation and dispersion ==="
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" \
	"${PROJECT_ROOT}/examples/_shared/finite_q_propagation.py" "${WORK_DIR}"
