#!/usr/bin/env bash
# End-to-end coupled finite-(Q_mu, Q_kappa) viscoelastic verification.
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
WORK_DIR="$(mktemp -d "${PROJECT_ROOT}/tmp/finite_q_coupled.XXXXXXXX")"
trap 'rm -rf -- "${WORK_DIR}"' EXIT

run_mode() {
	local physics="$1"
	local sub_dir="${WORK_DIR}/${physics}"
	mkdir -p "${sub_dir}/output"
	cd "${sub_dir}"
	cp "${CASE_DIR}/config.py" config.py
	if [ "${physics}" = "elastic" ]; then
		printf '\nq_mu = q_kappa = None\n' >> config.py
	fi
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" "${PROJECT_ROOT}/examples/_shared/mesh_gen.py"
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" -m preprocess
	if [ "${BACKEND}" = "cuda" ]; then
		"${BIN_DIR}/sem_solver_${physics}_cuda" --output-dir output
	else
		mpirun -n 2 "${BIN_DIR}/sem_solver_${physics}_mpi" --output-dir output
	fi
}

echo "=== Elastic baseline (${BACKEND}) ==="
run_mode elastic

echo "=== Coupled finite-(Q_mu, Q_kappa) SLS (${BACKEND}) ==="
run_mode viscoelastic

ln -s "${WORK_DIR}/elastic/output" "${WORK_DIR}/viscoelastic/elastic_output"
ln -s "${WORK_DIR}/viscoelastic/output" "${WORK_DIR}/viscoelastic/viscoelastic_output"

echo "=== Analytical coupled attenuation, dispersion, and pressure ==="
PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" \
	"${CASE_DIR}/verify.py" "${WORK_DIR}/viscoelastic"
