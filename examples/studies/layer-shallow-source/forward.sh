#!/bin/bash
# ==============
# layer-shallow-source/forward.sh
# ==============
# Stage 3: mesh + preprocess + forward solver (single 3D force vector).
# Usage: source forward.sh   (or bash forward.sh)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK_DIR="${SCRIPT_DIR}"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

if [ "${1:-}" = "--check" ]; then
	cd "${SCRIPT_DIR}"
	PYTHONPATH="${PROJECT_ROOT}" "${PROJECT_ROOT}/.venv/bin/python" -c \
		'from preprocess.config_loader import load_config; cfg = load_config("config.py"); print(f"layer-shallow-source elastic ranks={cfg.n_ranks}")'
	exit 0
fi

# Prior stages first (chain sources mesh.sh → helpers + setenv)
source "${SCRIPT_DIR}/preprocess.sh"

# ── Solver selection ──────────────────────────────────
# Uncomment ONE solver matching the pure-elastic configuration in config.py.
#   sem_solver_elastic_*        elastic solver (default for this case)
#   sem_solver_viscoelastic_*   SLS viscoelastic solver (requires finite or sentinel Q)
#   *_mpi           CPU OpenMPI (ranks from config.py:n_ranks)
#   *_cuda          CUDA single-GPU, no MPI
#   *_mpi_cuda      CUDA + MPI (multi-GPU cluster)
#
PROJECT_BIN="${PROJECT_BIN:-${SEM_BIN_DIR:-${PROJECT_DIR:-$(cd "$SCRIPT_DIR/../../.." && pwd)}/bin}}"
MEMLIMIT="$(cd "${SCRIPT_DIR}/../../.." && pwd)/scripts/with_mem_limit.sh"  # host RAM cap (SEM_MEM_LIMIT_GB, 0=off)

# (A) ELASTIC — CPU + MPI (default)
SOLVER="${PROJECT_BIN}/sem_solver_elastic_mpi"

# (B) ELASTIC — CUDA single GPU (no MPI)
# SOLVER="${PROJECT_BIN}/sem_solver_elastic_cuda"

# (C) ELASTIC — CUDA + MPI (multi-GPU cluster)
# SOLVER="${PROJECT_BIN}/sem_solver_elastic_mpi_cuda"

# (D) VISCOELASTIC — CPU + MPI
# SOLVER="${PROJECT_BIN}/sem_solver_viscoelastic_mpi"

# (E) VISCOELASTIC — CUDA single GPU (no MPI)
# SOLVER="${PROJECT_BIN}/sem_solver_viscoelastic_cuda"

# (F) VISCOELASTIC — CUDA + MPI (multi-GPU cluster)
# SOLVER="${PROJECT_BIN}/sem_solver_viscoelastic_mpi_cuda"

# (G) Custom rank count (overrides config.py:n_ranks)
# SOLVER="${PROJECT_BIN}/sem_solver_elastic_mpi"
# MPIRUN="mpirun -n 4"

# (H) Custom path / build variant
# SOLVER="${PROJECT_DIR}/build/forward/elastic/sem_solver_elastic_mpi"
# ──────────────────────────────────────────────────────

# ── Forward solver (single 3D force vector run) ───
echo ""
echo "=== Stage 3: Forward solver ==="
mkdir -p "${WORK_DIR}/output"
cd "${WORK_DIR}"

# Single-GPU CUDA solvers (*_cuda, not *_mpi_cuda) run standalone (no MPI)
if [[ ${SOLVER} == *_cuda && ${SOLVER} != *_mpi_cuda ]]; then
	echo "  solver: $(basename "${SOLVER}") (CUDA, no MPI)"
	"${SOLVER}" --output-dir output
else
	echo "  solver: $(basename "${SOLVER}") (${N_RANKS} ranks)"
	"${MEMLIMIT}" -- ${MPIRUN:-mpirun} -n ${N_RANKS:-1} "${SOLVER}" --output-dir output
fi

echo ""
echo "--- wavefield2vtk ---"
SEM_WVTK="${PROJECT_BIN}/sem_wavefield2vtk"
if [ -x "${SEM_WVTK}" ]; then
	LAST_STEP=$(ls output/record_*_*.h5 2>/dev/null | sed -E 's/.*record_[0-9]+_([0-9]+)\.h5/\1/' | sort -n | tail -n 1)
	if [ -n "${LAST_STEP}" ]; then
		echo "  C++ sem_wavefield2vtk (step=${LAST_STEP})"
		"${SEM_WVTK}" --model model.h5 --input-dir output --vtk-dir vtk --step "${LAST_STEP}"
	fi
fi
cd "${SCRIPT_DIR}"
echo ""
echo "=== Forward outputs ==="
showdir "${WORK_DIR}/output/"
echo ""
echo "Log files:"
showdir "${WORK_DIR}/log/"
echo ""
echo "=== Stage 3 complete ==="
