#!/bin/bash
# examples/studies/meshsize/fullspace24/compare.sh
# fullspace-cubic — solver / backend (GPU vs CPU) comparison case
#
# Usage:  bash examples/studies/meshsize/fullspace24/compare.sh
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$CASE_DIR/../../../.." && pwd)"
BIN="${SEM_BIN_DIR:-${PROJECT_ROOT}/bin}"
MEMLIMIT="${PROJECT_ROOT}/scripts/with_mem_limit.sh" # host RAM cap (SEM_MEM_LIMIT_GB, 0=off)

# ── Environment ──────────────────────────────────────────
source "${PROJECT_ROOT}/scripts/env.sh" >/dev/null 2>&1 || true

echo "=============================================================="
echo " CASE: meshsize/fullspace24"
echo "=============================================================="

# ── Stage 1: Mesh ──────────────────────────────────────────
echo ""
echo "=== Stage 1: Mesh ==="
cd "${CASE_DIR}"
PYTHONPATH="${PROJECT_ROOT}" python3 mesh_gen.py

n_cell=$(python3 -c "import h5py; f=h5py.File('${CASE_DIR}/model.h5','r'); print(f['topology/cell_to_surface'].shape[0])")
n_expected=$(python3 -c "import sys; sys.path.insert(0, '${CASE_DIR}'); import config; print(config.nx_elements * config.ny_elements * config.nz_elements)")
[ "$n_cell" = "$n_expected" ] || {
	echo "FAIL: n_elements=$n_cell, expected $n_expected"
	exit 1
}
echo "  elements: $n_cell (expected $n_expected)"

# ── Stage 2: Preprocess ────────────────────────────────────
echo ""
echo "=== Stage 2: Preprocess (cpp) ==="
cd "${CASE_DIR}"
if [ ! -x "${BIN}/sem_preprocess" ]; then
	bash "${PROJECT_ROOT}/scripts/build.sh" --target sem_preprocess >/dev/null 2>&1
	echo "  C++ preprocessor built"
else
	echo "  Using existing C++ preprocessor: ${BIN}/sem_preprocess"
fi

export PYTHONPATH="${PROJECT_ROOT}"
mkdir -p log
"${PROJECT_ROOT}/.venv/bin/python" -m preprocess > log/preprocess.log 2>&1 || {
	cat log/preprocess.log >&2
	echo "FAIL: preprocess failed" >&2
	exit 1
}
grep -E 'elements|ranks|nodes|Done|falling back' log/preprocess.log || true

[ -f "${CASE_DIR}/config.h5" ] || {
	echo "FAIL: config.h5 not created"
	exit 1
}

# ── Stage 2.5: SEM-internal parameter consistency (config.py vs artifacts) ──
echo ""
echo "=== Stage 2.5: SEM parameter consistency check ==="
python3 "${PROJECT_ROOT}/examples/_shared/check_sem_consistency.py" "${CASE_DIR}" || {
	echo "FAIL: config.py / config.h5 / model.h5 mismatch"
	exit 1
}

# ── Stage 3: Forward solver (elastic, cuda) ────────────────
echo ""
echo "=== Stage 3: Forward (elastic, cuda) ==="
echo ""
# Hermetic run: discard stale per-step records from any previous run
# (record_0_<step>.h5 — a shorter duration must not merge with longer ones).
rm -rf output
mkdir -p output
cd "${CASE_DIR}"

# fullspace is the GPU vs CPU comparison case — requires a GPU.
nvidia-smi >/dev/null 2>&1 || {
	echo "SKIP: no GPU available"
	exit 0
}

SEM_SOLVER="${BIN}/sem_solver_elastic_cuda"
[ -x "${SEM_SOLVER}" ] || {
	echo "FAIL: CUDA solver not found: ${SEM_SOLVER}"
	exit 1
}

"${MEMLIMIT}" -- "${SEM_SOLVER}" --output-dir output 2>&1 | grep "complete" || {
	echo "FAIL: solver failed"
	exit 1
}

# ── Stage 4: Basic verification ────────────────────────────
echo ""
echo "=== Stage 4: Basic verification ==="
[ -f output/wavefield_map_0.h5 ] || {
	echo "FAIL: output/wavefield_map_0.h5 missing"
	exit 1
}
n_records=$(find output -maxdepth 1 -type f -name 'record_0_*.h5' | wc -l)
[ "$n_records" -ge "1" ] || {
	echo "FAIL: no record_0_*.h5 files in output/"
	exit 1
}
echo "  records: $n_records"

python3 -c "
import glob, h5py, numpy as np
records = sorted(glob.glob('output/record_0_*.h5'))
max_disp = 0.0
for rec in records:
    with h5py.File(rec, 'r') as f:
        d = np.asarray(f['displacement'])
        if not np.all(np.isfinite(d)):
            raise SystemExit(f'{rec}: non-finite displacement')
        m = float(np.max(np.abs(d)))
        if m > max_disp: max_disp = m
print(f'max_displacement: {max_disp:.6g}')
if max_disp < 1.0:
    raise SystemExit(f'max_displacement {max_disp} too small (< 1.0)')
print('  displacement OK — PASSED')
" || {
	echo "FAIL: displacement verification failed"
	exit 1
}

# ── Stage 5: Analytical comparison (full-space Stokes) ─────
echo ""
echo "=== Stage 5: Analytical comparison (Stokes full-space) ==="
cd "${CASE_DIR}"

if [ "${SEM_SKIP_STAGE6:-0}" = "1" ]; then
	echo "  (skipped — SEM_SKIP_STAGE6=1)"
else
	python3 "${PROJECT_ROOT}/examples/_shared/analytical_compare.py" output/ --fullspace 2>&1 || {
		echo "FAIL: analytical comparison returned non-zero"
		exit 1
	}
fi

echo ""
echo "=============================================================="
echo " CASE meshsize/fullspace24: COMPLETE"
echo "=============================================================="
