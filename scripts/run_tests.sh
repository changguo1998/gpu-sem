#!/usr/bin/env bash
# ===========================================================================
# scripts/run_tests.sh
# ===========================================================================
# Unified test, verification, canonical example, and study runner for gpu-sem.
#
# Suites:
#   unit         L0/L1 pytest, C++ preprocess smoke, FP32/FP64 ctest, reference solvers
#   check        Fast syntax/config --check across all verification/study entries
#   canonical    L2 canonical pipelines (halfspace, layer, fullspace-cubic)
#   verification L3 analytical verification benchmarks (periodic, oblique-deformed, ...)
#   seven-group  FP64 seven-group scientific verification suite (1, 2, 3, 4a-c, 5, 6, 7)
#   studies      Standard parameter studies (layer-shallow-source, halfspace-50x50x25, ...)
#   results      Opt-in heavy convergence/interface suites (results/)
#   sls          Opt-in station-only SLS domain and refinement sweeps
#   meshsize     Opt-in five-grid meshsize study (examples/studies/meshsize)
#
# Aliases:
#   quick        unit,check (default)
#   standard     unit,check,canonical,verification,seven-group
#   all          unit,check,canonical,verification,seven-group,studies
#
# Strict acceptance mode (default):
#   Fails (exit 1) if any dependency is missing, any binary is stale relative
#   to its C++/CUDA sources, any build fails, any test or sub-test is skipped,
#   zero tests pass, or tmp/ (recursively across all subdirectories) is dirty.
#   Pass --allow-skip to downgrade missing prerequisites/inner skips to SKIP.
#
# Usage:
#   bash scripts/run_tests.sh
#   bash scripts/run_tests.sh --list
#   bash scripts/run_tests.sh --suite standard
#   bash scripts/run_tests.sh --suite standard --allow-skip
#   bash scripts/run_tests.sh --suite seven-group --dry-run
#   bash scripts/run_tests.sh --case seven-group-1,seven-group-4a,reciprocity
#   bash scripts/run_tests.sh --suite verification --backend cuda
# ===========================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SEM_TEST_PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
LOG_DIR="${PROJECT_ROOT}/log/test_runs"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_ID="${TIMESTAMP}_XXXXXX"
RUN_LOG_DIR="${LOG_DIR}/run_${RUN_ID}"
SUMMARY_FILE="${RUN_LOG_DIR}/summary_${RUN_ID}.txt"

SUITE_ARG="quick"
CASE_FILTER=""
BACKEND="auto"
BUILD_MISSING=false
DRY_RUN=false
LIST_ONLY=false
STRICT=true

usage() {
	cat <<'EOF'
Usage: bash scripts/run_tests.sh [OPTIONS]

Options:
  --suite SUITE[,SUITE...]  Suites to run (default: quick)
                            Suites:  unit, check, canonical, verification,
                            seven-group, studies, results, sls, meshsize
                            Aliases: quick (unit,check)
                                     standard (unit,check,canonical,verification,seven-group)
                                     all (unit,check,canonical,verification,seven-group,studies)
  --case NAME[,NAME...]     Run only named case(s) across any suite
  --backend MODE            Backend for verification suite: auto|cpu|cuda (default: auto)
  --build-missing           Build missing or stale C++/CUDA targets via scripts/build.sh
  --strict                  Strict acceptance mode (default): missing deps, stale binaries,
                            inner skips, build failures, or dirty tmp/ fail with exit 1
  --allow-skip              Allow missing prerequisites or inner skips to report SKIP
                            without failing the overall exit code
  --list                    Print the full catalog of suites and cases
  --dry-run                 Print selected cases and commands without executing
  -h, --help                Show this help message
EOF
}

while [ $# -gt 0 ]; do
	case "$1" in
	--suite)
		SUITE_ARG="${2:-}"
		shift 2
		;;
	--suite=*)
		SUITE_ARG="${1#*=}"
		shift
		;;
	--case)
		CASE_FILTER="${2:-}"
		shift 2
		;;
	--case=*)
		CASE_FILTER="${1#*=}"
		shift
		;;
	--backend)
		BACKEND="${2:-}"
		shift 2
		;;
	--backend=*)
		BACKEND="${1#*=}"
		shift
		;;
	--build-missing)
		BUILD_MISSING=true
		shift
		;;
	--strict)
		STRICT=true
		shift
		;;
	--allow-skip)
		STRICT=false
		shift
		;;
	--list)
		LIST_ONLY=true
		shift
		;;
	--dry-run)
		DRY_RUN=true
		shift
		;;
	-h | --help)
		usage
		exit 0
		;;
	*)
		echo "ERROR: unknown argument '$1'" >&2
		usage >&2
		exit 2
		;;
	esac
done

case "${BACKEND}" in
auto | cpu | cuda) ;;
*)
	echo "ERROR: invalid --backend '${BACKEND}' (expected: auto, cpu, cuda)" >&2
	exit 2
	;;
esac

# Load toolchain environment silently if available.
if [ -f "${PROJECT_ROOT}/scripts/env.sh" ]; then
	# shellcheck disable=SC1091
	source "${PROJECT_ROOT}/scripts/env.sh" >/dev/null 2>&1 || true
fi

export PATH
export PYTHONPATH="${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1

PYTHON_BIN="${PROJECT_ROOT}/.venv/bin/python"
REF_PYTHON="${REFERENCE_SOLVER_PYTHON:-${PROJECT_ROOT}/reference_solvers/.venv/bin/python}"
PYFK_LAYER_PYTHON="${PROJECT_ROOT}/examples/canonical/layer/.venv/bin/python"
PYFK_SHALLOW_PYTHON="${PROJECT_ROOT}/examples/studies/layer-shallow-source/.venv/bin/python"

HAS_GPU=false
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
	HAS_GPU=true
fi

DEFAULT_VERIF_BACKEND="${BACKEND}"
if [ "${DEFAULT_VERIF_BACKEND}" = "auto" ]; then
	if ${HAS_GPU}; then
		DEFAULT_VERIF_BACKEND="cuda"
	else
		DEFAULT_VERIF_BACKEND="cpu"
	fi
fi

# ── Catalog definition ─────────────────────────────────────
# Format: suite|name|requirement|description|command
declare -a CATALOG=()

register_entry() {
	CATALOG+=("$1|$2|$3|$4|$5")
}

# Suite: unit (L0/L1)
register_entry "unit" "pytest" "fp32-both" "Python unit and integration tests" \
	"'${PYTHON_BIN}' -m pytest tests --ignore=tests/preprocess/test_cpp_preprocess_smoke.py -q"
register_entry "unit" "cpp-preprocess-smoke" "bin-release-mpi" "Opt-in C++ sem_preprocess run smoke test" \
	"SEM_RUN_CPP_PREPROCESS_SMOKE=1 '${PYTHON_BIN}' -m pytest tests/preprocess/test_cpp_preprocess_smoke.py -q"
register_entry "unit" "ctest-fp32" "build-debug" "Catch2 C++/CUDA tests (FP32 Debug)" \
	"ctest --test-dir build-debug --output-on-failure --no-tests=error"
register_entry "unit" "ctest-fp64" "build-debug-fp64" "Catch2 C++/CUDA tests (FP64 Debug)" \
	"ctest --test-dir build-debug-fp64 --output-on-failure --no-tests=error"
register_entry "unit" "reference-solvers" "ref-venv" "Patched SeisCL & PyFK SLS reference solver checks" \
	"OPENBLAS_NUM_THREADS=1 '${REF_PYTHON}' -B reference_solvers/tests/check.py"

# Suite: check (fast syntax/config dry-run across all canonical, verification & study cases)
register_entry "check" "check-seven-group" "none" "Syntax check for seven_group_suite and delegates" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --check"
register_entry "check" "check-canonical" "none" "Syntax/config --check for all examples/canonical/* entries" \
	"check_all_canonical_entries"
register_entry "check" "check-verification" "none" "Syntax/config --check for all examples/verification/* entries" \
	"check_all_verification_entries"
register_entry "check" "check-studies" "none" "Syntax/config --check for examples/studies/* forward.sh entries" \
	"check_all_study_entries"

# Suite: canonical (L2)
register_entry "canonical" "halfspace" "bin-release" "Homogeneous half-space vs Johnson Lamb" \
	"bash scripts/run_all_examples.sh --case halfspace"
register_entry "canonical" "layer" "canonical-layer-deps" "Layered half-space vs PyFK" \
	"bash scripts/run_all_examples.sh --case layer"
register_entry "canonical" "fullspace-cubic" "gpu-release" "Full-space cubic CUDA vs Stokes" \
	"bash scripts/run_all_examples.sh --case fullspace-cubic"

# Suite: verification (L3 analytical verification benchmarks)
register_entry "verification" "periodic-smoke" "build-debug-fp64" "Periodic plane-wave FP64 Debug smoke (CPU/MPI/CUDA)" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug-fp64' bash examples/verification/periodic/forward.sh --smoke"
register_entry "verification" "oblique-deformed" "bin-debug" "3D oblique P/S waves on deformed periodic mesh" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/oblique-deformed/forward.sh ${DEFAULT_VERIF_BACKEND}"
register_entry "verification" "free-surface-rayleigh" "bin-debug" "Analytical Rayleigh surface wave (all 8 fields)" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/free-surface-rayleigh/forward.sh ${DEFAULT_VERIF_BACKEND}"
register_entry "verification" "visco-interface" "bin-fp64" "Viscoelastic planar interface complex Zoeppritz" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-fp64' bash examples/verification/visco-interface/forward.sh ${DEFAULT_VERIF_BACKEND}"
register_entry "verification" "sls-surface-modes" "bin-fp64" "Rayleigh and Love packet phase velocities and spatial attenuation" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-fp64' OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u examples/verification/visco-interface/surface.py --backend ${DEFAULT_VERIF_BACKEND}"
register_entry "verification" "sls-material-band" "none" "Causal Q bands and independent point-force reference" \
	"'${PYTHON_BIN}' -m results.sls.material_band"
register_entry "verification" "finite-q-s" "bin-debug" "Finite Q_mu shear attenuation and dispersion" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/finite-q-s/run.sh ${BACKEND}"
register_entry "verification" "finite-q-p" "bin-debug" "Finite Q_kappa bulk attenuation and dispersion" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/finite-q-p/run.sh ${BACKEND}"
register_entry "verification" "sls-coupled-waveform" "bin-fp64" "Full-space coupled station waveforms" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -m results.sls.propagation \"\${RUN_LOG_DIR}/coupled-waveform\" waveform ${DEFAULT_VERIF_BACKEND}"
register_entry "verification" "finite-q-coupled" "bin-debug" "Coupled finite-(Q_mu, Q_kappa) attenuation & pressure" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/finite-q-coupled/run.sh ${BACKEND}"
register_entry "verification" "cpml-nonuniform" "bin-debug" "Non-uniform stretched C-PML accuracy & 20 s stability" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/cpml-nonuniform/run.sh ${BACKEND}"
register_entry "verification" "grazing" "bin-debug" "Grazing-incidence C-PML reflection vs expanded domain" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/verification/grazing/run.sh ${BACKEND}"

# Suite: seven-group (FP64 operator, reciprocity, energy, Lamb, MMS, layered dispersion)
register_entry "seven-group" "seven-group-1" "fp64-both" "Group 1: Full 2187x2187 stiffness spectrum & rigid-body subspace" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 1"
register_entry "seven-group" "seven-group-2" "fp64-both" "Group 2: Source loading force/torque recovery (20 runs)" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 2"
register_entry "seven-group" "reciprocity" "bin-fp64" "Group 3: Full forward source-receiver reciprocity (1 & 2 ranks)" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 3"
register_entry "seven-group" "seven-group-4a" "fp64-both" "Group 4A: Elastic external work & discrete energy balance" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 4a"
register_entry "seven-group" "seven-group-4b" "build-debug-fp64" "Group 4B: SLS material-point branch energy & dissipation" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 4b"
register_entry "seven-group" "seven-group-4c" "fp64-both" "Group 4C: Periodic SLS standing wave energy & --resume cross-check" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 4c"
register_entry "seven-group" "surface-lamb" "bin-fp64" "Group 5: Strict free-surface force to buried receiver Lamb" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 5"
register_entry "seven-group" "seven-group-6" "fp64-both" "Group 6: Variable-coeff order-5 MMS & --resume cross-check" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 6"
register_entry "seven-group" "layered-surface-waves" "bin-fp64" "Group 7: Two-layer Love & Rayleigh fundamental modes" \
	"'${PYTHON_BIN}' examples/verification/seven_group_suite.py --group 7"

# Suite: studies (parameter & large-domain studies)
register_entry "studies" "layer-shallow-source" "study-shallow-deps" "Layered half-space shallow source (100 m) vs PyFK" \
	"bash examples/studies/layer-shallow-source/compare.sh"
register_entry "studies" "layer-surface-source-cpp" "gpu-and-pyfk-layer" "Pure C++ surface-source layered half-space + PyFK [0,2)s" \
	"bash examples/studies/layer-surface-source-cpp/compare.sh"
register_entry "studies" "fullspace-expanded" "gpu-release" "Expanded full-space (28^3) CUDA vs Stokes" \
	"bash examples/studies/fullspace-expanded/compare.sh"
register_entry "studies" "fullspace-40cube-ref" "fullspace-40cube-output" "40^3 full-space reference quadrature convergence" \
	"'${PYTHON_BIN}' examples/studies/fullspace-40cube/check_reference_convergence.py"
register_entry "studies" "halfspace-50x50x25" "gpu-debug" "Large half-space (50x50x25) CUDA vs converged Lamb" \
	"SEM_REUSE_OUTPUT=0 SEM_REUSE_PREPROCESSED=0 SEM_BIN_DIR='${PROJECT_ROOT}/bin-debug' bash examples/studies/halfspace-50x50x25/run.sh"

# Suite: results (opt-in heavy convergence & interface studies)
register_entry "sls" "sls-stability" "gpu-fp64" "Station-only SLS stability" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.stability stability \"\${RUN_LOG_DIR}/stability\""
register_entry "sls" "sls-reciprocity" "gpu-fp64" "Station-only SLS reciprocity" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.stability reciprocity \"\${RUN_LOG_DIR}/reciprocity\""
register_entry "sls" "sls-parallel" "gpu-fp64" "Station-only SLS parallel" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.stability parallel \"\${RUN_LOG_DIR}/parallel\""
register_entry "sls" "sls-restart" "gpu-fp64" "SLS station-only trajectory after CUDA and two-rank MPI resume" \
	"'${PYTHON_BIN}' -u tests/test_restart_trajectory.py"
register_entry "sls" "sls-layered-scale" "gpu-fp64" "SLS 50x50x25 layered benchmark vs PyFK" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.layered_scale \"\${RUN_LOG_DIR}/layered-scale\""
register_entry "sls" "sls-boundary" "bin-release-mpi" "Station-only CPU MPI boundary diagnostics" \
	"bash scripts/with_mem_limit.sh -- '${PYTHON_BIN}' -u -m results.sls.propagation \"\${RUN_LOG_DIR}/boundary\" mpi"
register_entry "sls" "sls-wide-low" "bin-fp64" "Station-only 0.5-2 Hz SLS propagation" \
	"OPENBLAS_NUM_THREADS=1 bash scripts/with_mem_limit.sh -- '${PYTHON_BIN}' -u -m results.sls.propagation \"\${RUN_LOG_DIR}/wide-low\" wide-low"
register_entry "sls" "sls-wide-high" "bin-fp64" "Station-only 2-3 Hz SLS propagation" \
	"OPENBLAS_NUM_THREADS=1 bash scripts/with_mem_limit.sh -- '${PYTHON_BIN}' -u -m results.sls.propagation \"\${RUN_LOG_DIR}/wide-high\" wide-high"
register_entry "sls" "sls-refine" "bin-fp64" "Station-only FP64 space and time refinement" \
	"OPENBLAS_NUM_THREADS=1 bash scripts/with_mem_limit.sh -- '${PYTHON_BIN}' -u -m results.sls.refine_stations \"\${SEM_SLS_REFINE_DIR:-\${RUN_LOG_DIR}/refine}\""
register_entry "results" "sls-mms" "build-debug-fp64" "Variable-coefficient SLS manufactured solution" \
	"'${PYTHON_BIN}' -m results.sls.mms"
register_entry "results" "sls-depth" "gpu-fp64" "Depth-dependent Q across CPU, MPI and CUDA" \
	"'${PYTHON_BIN}' -m results.sls.station_cases \"\${RUN_LOG_DIR}/sls-depth\""
register_entry "results" "sls-controls" "none" "SLS spectral controls on two receiver lines" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -m results.sls.spectrum"
register_entry "results" "sls-history-stations" "gpu-fp64" "SLS historical meshes with station output" \
	"'${PYTHON_BIN}' -m results.sls.propagation \"\${RUN_LOG_DIR}/sls-history\" cuda"
register_entry "results" "sls-p4-reference" "ref-venv" "SLS packet and PyFK reference convergence" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.p4 reference \"\${RUN_LOG_DIR}/p4-reference\""
register_entry "results" "sls-p4-preflight" "gpu-release" "SLS resource pilots" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.p4 preflight \"\${RUN_LOG_DIR}/p4-preflight\""
register_entry "results" "sls-cpml-packets" "gpu-release" "SLS C-PML reflection versus expanded packets" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.p4 packets \"\${RUN_LOG_DIR}/p4-packets\""
register_entry "results" "sls-cpml-distance" "gpu-release" "SLS station error versus boundary distance" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.p4 distance \"\${RUN_LOG_DIR}/p4-distance\""
register_entry "results" "sls-critical-interface" "gpu-release" "SLS critical and postcritical conversion" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.p4 critical \"\${RUN_LOG_DIR}/p4-critical\""
register_entry "results" "sls-layered-broadband" "gpu-ref-venv" "SLS multilayer broadband response and loss increment" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.p4 layered \"\${RUN_LOG_DIR}/p4-layered\""
register_entry "results" "sls-geometry-reference" "ref-venv" "SLS geometry-reference" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.scattering reference \"\${RUN_LOG_DIR}/scattering-reference\" && OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.modes reference \"\${RUN_LOG_DIR}/modes-reference\" && OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.tilted reference \"\${RUN_LOG_DIR}/tilted-reference\""
register_entry "results" "sls-geometry-preflight" "gpu-release" "SLS geometry-preflight" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.modes pilot \"\${RUN_LOG_DIR}/modes-pilot\" && OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.geometry \"\${RUN_LOG_DIR}/geometry\""
register_entry "results" "sls-tilted-lamb" "gpu-ref-venv" "SLS tilted-lamb" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.tilted verify \"\${RUN_LOG_DIR}/tilted-verify\""
register_entry "results" "sls-canyon-sh" "gpu-release" "SLS canyon-sh" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.scattering canyon \"\${RUN_LOG_DIR}/scattering-canyon\""
register_entry "results" "sls-multilayer-modes" "gpu-release" "SLS multilayer-modes" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.modes verify \"\${RUN_LOG_DIR}/modes-verify\""
register_entry "results" "sls-sphere" "gpu-release" "SLS sphere" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u -m results.sls.scattering sphere \"\${RUN_LOG_DIR}/scattering-sphere\""
register_entry "results" "elastic-geometry-preflight" "gpu-release" "Elastic geometry CUDA pilot" \
	"'${PYTHON_BIN}' -u -m results.elastic.preflight \"\${RUN_LOG_DIR}/geometry\""
register_entry "results" "elastic-tilted-lamb" "gpu-release" "Elastic tilted station comparison" \
	"'${PYTHON_BIN}' -u -m results.elastic.verify_geometry tilted \"\${RUN_LOG_DIR}/tilted\""
register_entry "results" "elastic-canyon-sh" "gpu-release" "Elastic canyon station comparison" \
	"'${PYTHON_BIN}' -u -m results.elastic.verify_geometry canyon \"\${RUN_LOG_DIR}/canyon\""
register_entry "results" "elastic-sphere" "gpu-sphere" "Elastic sphere FP32 and FP64 station comparison" \
	"'${PYTHON_BIN}' -u -m results.elastic.verify_geometry sphere \"\${RUN_LOG_DIR}/sphere\""
register_entry "results" "elastic-interface" "gpu-release" "Normal-incidence density-jump interface (8/12/16 cubes)" \
	"'${PYTHON_BIN}' results/elastic/interface.py"
register_entry "results" "elastic-zoeppritz" "gpu-release" "Oblique elastic Zoeppritz & supercritical evanescent suite" \
	"'${PYTHON_BIN}' results/elastic/zoeppritz.py"
register_entry "results" "sls-convergence" "gpu-ref-venv" "SLS C-PML scan & error decomposition vs SeisCL" \
	"OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u results/sls/convergence.py pml_scan wide_decomp --output \"\${RUN_LOG_DIR}/convergence.csv\""
register_entry "results" "sls-surface" "gpu-fp64" "Station-only SLS half-space and two-, three-, five-layer comparison vs PyFK" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-fp64' OPENBLAS_NUM_THREADS=1 '${PYTHON_BIN}' -u results/sls/convergence.py surface --output \"\${RUN_LOG_DIR}/surface.csv\""
register_entry "results" "refinement-periodic" "gpu-fp64" "FP64 Richardson time-extrapolated spatial refinement (24 runs)" \
	"SEM_BIN_DIR='${PROJECT_ROOT}/bin-fp64' bash results/refinement/periodic.sh"
register_entry "results" "periodic-suite" "gpu-fp64" "FP64 periodic space-time convergence & energy suite (10 runs)" \
	"SEM_PERIODIC_RESUME=0 SEM_PERIODIC_OUT_DIR=\"\${RUN_LOG_DIR}/periodic\" SEM_BIN_DIR='${PROJECT_ROOT}/bin-fp64' bash results/periodic/suite.sh"

# Suite: meshsize (opt-in five-grid study)
register_entry "meshsize" "meshsize-study" "gpu-release" "Five-grid convergence study (fullspace18..28)" \
	"SEM_MESHSIZE_RESULTS_DIR=\"\${RUN_LOG_DIR}/meshsize\" bash examples/studies/meshsize/run_study.sh"

# Internal check helper functions invoked from eval commands above.
check_all_canonical_entries() {
	local failed=0
	local entry
	for entry in "${PROJECT_ROOT}"/examples/canonical/*; do
		[ -d "${entry}" ] || continue
		local name
		name="$(basename "${entry}")"
		if [ -f "${entry}/forward.sh" ]; then
			echo "Checking canonical/${name}/forward.sh --check"
			if ! bash "${entry}/forward.sh" --check; then
				echo "FAIL: canonical/${name}/forward.sh --check" >&2
				failed=1
			fi
		fi
	done
	return "${failed}"
}

check_all_verification_entries() {
	local failed=0
	local entry
	for entry in "${PROJECT_ROOT}"/examples/verification/*; do
		[ -d "${entry}" ] || continue
		local name
		name="$(basename "${entry}")"
		if [ -f "${entry}/run.sh" ]; then
			echo "Checking verification/${name}/run.sh --check"
			if ! bash "${entry}/run.sh" --check; then
				echo "FAIL: verification/${name}/run.sh --check" >&2
				failed=1
			fi
		elif [ -f "${entry}/forward.sh" ]; then
			echo "Checking verification/${name}/forward.sh --check"
			if ! bash "${entry}/forward.sh" --check; then
				echo "FAIL: verification/${name}/forward.sh --check" >&2
				failed=1
			fi
		fi
	done
	return "${failed}"
}

check_all_study_entries() {
	local failed=0
	local entry
	for entry in "${PROJECT_ROOT}"/examples/studies/*; do
		[ -d "${entry}" ] || continue
		local name
		name="$(basename "${entry}")"
		if [ -f "${entry}/forward.sh" ]; then
			echo "Checking studies/${name}/forward.sh --check"
			if ! bash "${entry}/forward.sh" --check; then
				echo "FAIL: studies/${name}/forward.sh --check" >&2
				failed=1
			fi
		fi
	done
	return "${failed}"
}

# ── Suite expansion ────────────────────────────────────────
expand_suites() {
	local raw="$1"
	local -a out=()
	local token
	for token in $(echo "${raw}" | tr ',' ' '); do
		case "${token}" in
		quick) out+=("unit" "check") ;;
		standard) out+=("unit" "check" "canonical" "verification" "seven-group") ;;
		all) out+=("unit" "check" "canonical" "verification" "seven-group" "studies") ;;
		unit | check | canonical | verification | seven-group | studies | results | sls | meshsize)
			out+=("${token}")
			;;
		*)
			echo "ERROR: unknown suite '${token}'" >&2
			usage >&2
			exit 2
			;;
		esac
	done
	# Deduplicate preserving order
	local seen=" "
	local item
	for item in "${out[@]}"; do
		if [[ "${seen}" != *" ${item} "* ]]; then
			seen+="${item} "
			echo "${item}"
		fi
	done
}

# ── List catalog ───────────────────────────────────────────
if ${LIST_ONLY}; then
	printf "%-14s %-26s %-24s %s\n" "SUITE" "CASE" "REQUIREMENT" "DESCRIPTION"
	printf "%-14s %-26s %-24s %s\n" "-----" "----" "-----------" "-----------"
	for entry in "${CATALOG[@]}"; do
		IFS='|' read -r suite name req desc _cmd <<<"${entry}"
		printf "%-14s %-26s %-24s %s\n" "${suite}" "${name}" "${req}" "${desc}"
	done
	exit 0
fi

# ── Filter selected entries ────────────────────────────────
declare -a SELECTED=()
if [ -n "${CASE_FILTER}" ]; then
	for requested in $(echo "${CASE_FILTER}" | tr ',' ' '); do
		matched=false
		for entry in "${CATALOG[@]}"; do
			IFS='|' read -r suite name req desc cmd <<<"${entry}"
			if [ "${name}" = "${requested}" ]; then
				SELECTED+=("${entry}")
				matched=true
				break
			fi
		done
		if ! ${matched}; then
			echo "ERROR: unknown case '${requested}'. Run with --list to see valid cases." >&2
			exit 2
		fi
	done
else
	mapfile -t ACTIVE_SUITES < <(expand_suites "${SUITE_ARG}")
	for active_suite in "${ACTIVE_SUITES[@]}"; do
		for entry in "${CATALOG[@]}"; do
			IFS='|' read -r suite name req desc cmd <<<"${entry}"
			if [ "${suite}" = "${active_suite}" ]; then
				SELECTED+=("${entry}")
			fi
		done
	done
fi

if [ "${#SELECTED[@]}" -eq 0 ]; then
	echo "ERROR: no tests selected." >&2
	exit 2
fi

# ── Dry run ────────────────────────────────────────────────
if ${DRY_RUN}; then
	echo "=== Selected Tests (${#SELECTED[@]}, mode=$(${STRICT} && echo strict || echo allow-skip)) ==="
	for entry in "${SELECTED[@]}"; do
		IFS='|' read -r suite name req desc cmd <<<"${entry}"
		printf "  [%-12s] %-26s (%s)\n    %s\n" "${suite}" "${name}" "${req}" "${cmd}"
	done
	exit 0
fi

# Require project Python environment up front.
if [ ! -x "${PYTHON_BIN}" ]; then
	echo "ERROR: project Python environment not found at ${PYTHON_BIN}" >&2
	exit 1
fi

# ── Build & binary freshness checks ────────────────────────
REQ_ERROR=""
STALE_REASON=""

SHARED_CORE_DEPS=(
	"${PROJECT_ROOT}/forward/share/include"
	"${PROJECT_ROOT}/forward/share/src/assembly.cpp"
	"${PROJECT_ROOT}/forward/share/src/attenuation.cpp"
	"${PROJECT_ROOT}/forward/share/src/io.cpp"
	"${PROJECT_ROOT}/forward/share/src/pml.cpp"
	"${PROJECT_ROOT}/forward/share/src/record.cpp"
	"${PROJECT_ROOT}/forward/share/src/restart.cpp"
	"${PROJECT_ROOT}/forward/share/src/station.cpp"
)

SHARED_MPI_DEPS=(
	"${SHARED_CORE_DEPS[@]}"
	"${PROJECT_ROOT}/forward/share/src/exchange.cpp"
	"${PROJECT_ROOT}/forward/share/src/solver.cpp"
)

SHARED_CUDA_NOMPI_DEPS=(
	"${SHARED_CORE_DEPS[@]}"
	"${PROJECT_ROOT}/forward/share/src/cuda_step.cu"
	"${PROJECT_ROOT}/forward/share/src/exchange_noop.cpp"
	"${PROJECT_ROOT}/forward/share/src/solver.cpp"
)

SHARED_CUDA_MPI_DEPS=(
	"${SHARED_CORE_DEPS[@]}"
	"${PROJECT_ROOT}/forward/share/src/cuda_step.cu"
	"${PROJECT_ROOT}/forward/share/src/exchange.cpp"
	"${PROJECT_ROOT}/forward/share/src/solver.cpp"
)

PREPROCESS_DEPS=(
	"${PROJECT_ROOT}/preprocess/include"
	"${PROJECT_ROOT}/preprocess/cpp/config_default.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/config_writer.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/cpml.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/debug.hpp"
	"${PROJECT_ROOT}/preprocess/cpp/main.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/material_sampling.hpp"
	"${PROJECT_ROOT}/preprocess/cpp/metis_partition.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/partition_writer.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/pml_widths.hpp"
	"${PROJECT_ROOT}/preprocess/cpp/sem_preprocess.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/source_locator.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/stage2_main.cpp"
	"${PROJECT_ROOT}/preprocess/cpp/station_locator.cpp"
)

VTK_COMMON_DEPS=(
	"${PROJECT_ROOT}/tools/cpp/h5io.hpp"
	"${PROJECT_ROOT}/tools/cpp/topology.hpp"
	"${PROJECT_ROOT}/tools/cpp/vtk_writer.hpp"
)

# Verify <binary> exists, is executable, and is not older than any file/dir in <deps...>.
check_binary_fresh() {
	local binary="$1"
	shift
	if [ ! -x "${binary}" ]; then
		STALE_REASON="missing binary ${binary#"${PROJECT_ROOT}"/}"
		return 1
	fi
	local dep newer_file
	for dep in "$@"; do
		[ -e "${dep}" ] || continue
		if [ -f "${dep}" ]; then
			if [ "${dep}" -nt "${binary}" ]; then
				STALE_REASON="stale binary ${binary#"${PROJECT_ROOT}"/} (older than ${dep#"${PROJECT_ROOT}"/})"
				return 1
			fi
		elif [ -d "${dep}" ]; then
			if ! newer_file="$(find "${dep}" -type f \( -name '*.cpp' -o -name '*.hpp' -o -name '*.cu' -o -name '*.cuh' -o -name '*.c' -o -name '*.h' \) -newer "${binary}" -print -quit)"; then
				STALE_REASON="failed to inspect dependency directory ${dep#"${PROJECT_ROOT}"/} for ${binary#"${PROJECT_ROOT}"/}"
				return 1
			fi
			if [ -n "${newer_file}" ]; then
				STALE_REASON="stale binary ${binary#"${PROJECT_ROOT}"/} (older than ${newer_file#"${PROJECT_ROOT}"/})"
				return 1
			fi
		fi
	done
	return 0
}

check_runtime_bin_dir() {
	local bin_dir="$1"
	local require_cuda="$2"

	check_binary_fresh "${bin_dir}/sem_solver_elastic_mpi" \
		"${SHARED_MPI_DEPS[@]}" \
		"${PROJECT_ROOT}/forward/elastic/src/main.cpp" \
		"${PROJECT_ROOT}/forward/elastic/src/element_cpu.cpp" || return 1

	check_binary_fresh "${bin_dir}/sem_solver_viscoelastic_mpi" \
		"${SHARED_MPI_DEPS[@]}" \
		"${PROJECT_ROOT}/forward/viscoelastic/src/main.cpp" \
		"${PROJECT_ROOT}/forward/viscoelastic/src/element_cpu.cpp" || return 1

	local suffix="${bin_dir#"${PROJECT_ROOT}/bin"}"
	local cache_file="${PROJECT_ROOT}/build${suffix}/CMakeCache.txt"
	local cached_user_cfg=""
	if [ -f "${cache_file}" ]; then
		cached_user_cfg="$(sed -n 's/^SEM_USER_CONFIG:[^=]*=//p' "${cache_file}" | head -n 1)"
	fi
	if [ -n "${cached_user_cfg}" ]; then
		check_binary_fresh "${bin_dir}/sem_preprocess" \
			"${PREPROCESS_DEPS[@]}" \
			"${cached_user_cfg}" || return 1
	else
		check_binary_fresh "${bin_dir}/sem_preprocess" \
			"${PREPROCESS_DEPS[@]}" || return 1
	fi

	local pair tool_bin tool_src
	for pair in \
		"sem_model2vtk:model2vtk.cpp" \
		"sem_partition2vtk:partition2vtk.cpp" \
		"sem_wavefield2vtk:wavefield2vtk.cpp" \
		"sem_wavefield2vtk_detail:wavefield2vtk_detail.cpp"; do
		tool_bin="${pair%%:*}"
		tool_src="${pair##*:}"
		check_binary_fresh "${bin_dir}/${tool_bin}" \
			"${VTK_COMMON_DEPS[@]}" \
			"${PROJECT_ROOT}/tools/cpp/${tool_src}" || return 1
	done

	if [ "${require_cuda}" = "true" ]; then
		check_binary_fresh "${bin_dir}/sem_solver_elastic_cuda" \
			"${SHARED_CUDA_NOMPI_DEPS[@]}" \
			"${PROJECT_ROOT}/forward/elastic/src/main.cpp" \
			"${PROJECT_ROOT}/forward/elastic/src/element_cuda.cu" || return 1
		check_binary_fresh "${bin_dir}/sem_solver_viscoelastic_cuda" \
			"${SHARED_CUDA_NOMPI_DEPS[@]}" \
			"${PROJECT_ROOT}/forward/viscoelastic/src/main.cpp" \
			"${PROJECT_ROOT}/forward/viscoelastic/src/element_cuda.cu" || return 1
		if command -v mpirun >/dev/null 2>&1 ||
			[ -e "${bin_dir}/sem_solver_elastic_mpi_cuda" ] ||
			[ -e "${bin_dir}/sem_solver_viscoelastic_mpi_cuda" ]; then
			check_binary_fresh "${bin_dir}/sem_solver_elastic_mpi_cuda" \
				"${SHARED_CUDA_MPI_DEPS[@]}" \
				"${PROJECT_ROOT}/forward/elastic/src/main.cpp" \
				"${PROJECT_ROOT}/forward/elastic/src/element_cuda.cu" || return 1
			check_binary_fresh "${bin_dir}/sem_solver_viscoelastic_mpi_cuda" \
				"${SHARED_CUDA_MPI_DEPS[@]}" \
				"${PROJECT_ROOT}/forward/viscoelastic/src/main.cpp" \
				"${PROJECT_ROOT}/forward/viscoelastic/src/element_cuda.cu" || return 1
		fi
	fi
	return 0
}

check_debug_test_dir() {
	local build_dir="$1"
	local require_cuda="$2"

	if [ ! -f "${build_dir}/CTestTestfile.cmake" ]; then
		STALE_REASON="missing ${build_dir#"${PROJECT_ROOT}"/}/CTestTestfile.cmake"
		return 1
	fi

	local test_name
	for test_name in \
		test_gll \
		test_element \
		test_pml \
		test_sls \
		test_io \
		test_restart \
		test_record \
		test_station \
		test_assembly \
		test_exchange \
		test_global_stiffness \
		test_elastic_work \
		test_mms_variable_elastic; do
		check_binary_fresh "${build_dir}/tests/${test_name}" \
			"${SHARED_MPI_DEPS[@]}" \
			"${PROJECT_ROOT}/forward/elastic/src/element_cpu.cpp" \
			"${PROJECT_ROOT}/tests/${test_name}.cpp" || return 1
	done

	for test_name in test_sls_finite_q test_visco_energy; do
		check_binary_fresh "${build_dir}/tests/${test_name}" \
			"${SHARED_MPI_DEPS[@]}" \
			"${PROJECT_ROOT}/forward/viscoelastic/src/element_cpu.cpp" \
			"${PROJECT_ROOT}/tests/${test_name}.cpp" || return 1
	done

	check_binary_fresh "${build_dir}/tests/test_source_force_torque" \
		"${SHARED_CORE_DEPS[@]}" \
		"${PROJECT_ROOT}/preprocess/include" \
		"${PROJECT_ROOT}/preprocess/cpp/debug.hpp" \
		"${PROJECT_ROOT}/preprocess/cpp/source_locator.cpp" \
		"${PROJECT_ROOT}/preprocess/cpp/config_writer.cpp" \
		"${PROJECT_ROOT}/tests/test_source_force_torque.cpp" || return 1

	if { [ "${require_cuda}" = "true" ] || [ -e "${build_dir}/tests/test_element_cuda" ]; } &&
		[ -f "${PROJECT_ROOT}/tests/test_element_cuda.cu" ]; then
		check_binary_fresh "${build_dir}/tests/test_element_cuda" \
			"${SHARED_CUDA_NOMPI_DEPS[@]}" \
			"${PROJECT_ROOT}/forward/elastic/src/element_cuda.cu" \
			"${PROJECT_ROOT}/tests/test_element_cuda.cu" || return 1
	fi
	return 0
}

has_fresh_bin_release() {
	local require_cuda="$1"
	check_runtime_bin_dir "${PROJECT_ROOT}/bin" "${require_cuda}"
}

has_fresh_build_debug() {
	local require_cuda="$1"
	check_runtime_bin_dir "${PROJECT_ROOT}/bin-debug" "${require_cuda}" &&
		check_debug_test_dir "${PROJECT_ROOT}/build-debug" "${require_cuda}"
}

has_fresh_bin_fp64() {
	local require_cuda="$1"
	check_runtime_bin_dir "${PROJECT_ROOT}/bin-fp64" "${require_cuda}"
}

has_fresh_build_debug_fp64() {
	local require_cuda="$1"
	check_runtime_bin_dir "${PROJECT_ROOT}/bin-debug-fp64" "${require_cuda}" &&
		check_debug_test_dir "${PROJECT_ROOT}/build-debug-fp64" "${require_cuda}"
}

ensure_build_dir() {
	local mode="$1"
	local build_log="$2"
	local want_cuda="false"
	if [ "${DEFAULT_VERIF_BACKEND}" = "cuda" ]; then
		want_cuda="true"
	elif [ "${BACKEND}" != "cpu" ] && ${HAS_GPU}; then
		want_cuda="true"
	fi
	case "${mode}" in
	bin-release)
		if ! has_fresh_bin_release "false"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for bin/ (see ${build_log})"
					return 1
				fi
				if ! has_fresh_bin_release "false"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh or --build-missing)"
				return 1
			fi
		fi
		;;
	bin-release-cuda)
		if ! has_fresh_bin_release "true"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" --backend cuda >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for CUDA bin/ (see ${build_log})"
					return 1
				fi
				if ! has_fresh_bin_release "true"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh or --build-missing)"
				return 1
			fi
		fi
		;;
	build-debug)
		if ! has_fresh_build_debug "${want_cuda}"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" --debug >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for build-debug (see ${build_log})"
					return 1
				fi
				if ! has_fresh_build_debug "${want_cuda}"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh --debug or --build-missing)"
				return 1
			fi
		fi
		;;
	bin-debug)
		local debug_cuda="false"
		if [ "${DEFAULT_VERIF_BACKEND}" = "cuda" ]; then
			debug_cuda="true"
		fi
		if ! check_runtime_bin_dir "${PROJECT_ROOT}/bin-debug" "${debug_cuda}"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" --debug >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for bin-debug (see ${build_log})"
					return 1
				fi
				if ! check_runtime_bin_dir "${PROJECT_ROOT}/bin-debug" "${debug_cuda}"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh --debug or --build-missing)"
				return 1
			fi
		fi
		;;
	build-debug-fp64)
		if ! has_fresh_build_debug_fp64 "${want_cuda}"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" --debug --fp64 >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for build-debug-fp64 (see ${build_log})"
					return 1
				fi
				if ! has_fresh_build_debug_fp64 "${want_cuda}"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh --debug --fp64 or --build-missing)"
				return 1
			fi
		fi
		;;
	bin-fp64)
		if ! has_fresh_bin_fp64 "false"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" --fp64 >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for bin-fp64 (see ${build_log})"
					return 1
				fi
				if ! has_fresh_bin_fp64 "false"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh --fp64 or --build-missing)"
				return 1
			fi
		fi
		;;
	bin-fp64-cuda)
		if ! has_fresh_bin_fp64 "true"; then
			if ${BUILD_MISSING}; then
				if ! bash "${PROJECT_ROOT}/scripts/build.sh" --fp64 --backend cuda >>"${build_log}" 2>&1; then
					REQ_ERROR="build failed for CUDA bin-fp64 (see ${build_log})"
					return 1
				fi
				if ! has_fresh_bin_fp64 "true"; then
					REQ_ERROR="${STALE_REASON} after build (see ${build_log})"
					return 1
				fi
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh --fp64 or --build-missing)"
				return 1
			fi
		fi
		;;
	esac
	return 0
}

prepare_requirement() {
	local req="$1"
	local build_log="$2"
	REQ_ERROR=""
	case "${req}" in
	none) return 0 ;;
	bin-release)
		ensure_build_dir bin-release "${build_log}" || return 1
		;;
	bin-release-mpi)
		if ! command -v mpirun >/dev/null 2>&1; then
			REQ_ERROR="mpirun not available on PATH"
			return 1
		fi
		ensure_build_dir bin-release "${build_log}" || return 1
		;;
	fp32-both)
		if ${HAS_GPU}; then
			ensure_build_dir bin-release-cuda "${build_log}" || return 1
		else
			ensure_build_dir bin-release "${build_log}" || return 1
		fi
		ensure_build_dir build-debug "${build_log}" || return 1
		;;
	canonical-layer-deps)
		ensure_build_dir bin-release "${build_log}" || return 1
		if [ ! -x "${PYFK_LAYER_PYTHON}" ]; then
			REQ_ERROR="PyFK environment missing at ${PYFK_LAYER_PYTHON}"
			return 1
		fi
		;;
	study-shallow-deps)
		ensure_build_dir bin-release "${build_log}" || return 1
		if [ ! -x "${PYFK_SHALLOW_PYTHON}" ]; then
			REQ_ERROR="PyFK environment missing at ${PYFK_SHALLOW_PYTHON}"
			return 1
		fi
		;;
	bin-debug)
		ensure_build_dir bin-debug "${build_log}" || return 1
		;;
	build-debug)
		ensure_build_dir build-debug "${build_log}" || return 1
		;;
	build-debug-fp64)
		ensure_build_dir build-debug-fp64 "${build_log}" || return 1
		;;
	bin-fp64)
		ensure_build_dir bin-fp64 "${build_log}" || return 1
		;;
	fp64-both)
		ensure_build_dir build-debug-fp64 "${build_log}" || return 1
		ensure_build_dir bin-fp64 "${build_log}" || return 1
		;;
	ref-venv)
		if [ ! -x "${REF_PYTHON}" ]; then
			REQ_ERROR="reference_solvers/.venv not installed"
			return 1
		fi
		;;
	gpu)
		if ! ${HAS_GPU}; then
			REQ_ERROR="no accessible GPU"
			return 1
		fi
		;;
	gpu-release)
		prepare_requirement gpu "${build_log}" || return 1
		ensure_build_dir bin-release-cuda "${build_log}" || return 1
		;;
	gpu-debug)
		prepare_requirement gpu "${build_log}" || return 1
		if ! check_runtime_bin_dir "${PROJECT_ROOT}/bin-debug" "true"; then
			if ${BUILD_MISSING}; then
				ensure_build_dir build-debug "${build_log}" || return 1
			else
				REQ_ERROR="${STALE_REASON} (rebuild with: bash scripts/build.sh --debug or --build-missing)"
				return 1
			fi
		fi
		;;
	gpu-fp64)
		prepare_requirement gpu "${build_log}" || return 1
		ensure_build_dir bin-fp64-cuda "${build_log}" || return 1
		;;
	gpu-sphere)
		prepare_requirement gpu-release "${build_log}" || return 1
		prepare_requirement gpu-fp64 "${build_log}" || return 1
		local directory
		for directory in bin bin-fp64; do
			if [ ! -x "${PROJECT_ROOT}/${directory}/sem_elastic_packet_cuda" ]; then
				REQ_ERROR="missing ${directory}/sem_elastic_packet_cuda"
				return 1
			fi
		done
		;;
	gpu-and-pyfk-layer)
		prepare_requirement gpu-release "${build_log}" || return 1
		if [ ! -f "${PROJECT_ROOT}/build/CMakeCache.txt" ]; then
			REQ_ERROR="missing build/CMakeCache.txt (run scripts/build.sh first)"
			return 1
		fi
		if [ ! -x "${PYFK_LAYER_PYTHON}" ]; then
			REQ_ERROR="PyFK environment missing at ${PYFK_LAYER_PYTHON}"
			return 1
		fi
		;;
	gpu-ref-venv)
		prepare_requirement gpu-release "${build_log}" || return 1
		if [ ! -x "${REF_PYTHON}" ]; then
			REQ_ERROR="reference_solvers/.venv not installed"
			return 1
		fi
		;;
	fullspace-40cube-output)
		if [ ! -f "${PROJECT_ROOT}/examples/studies/fullspace-40cube/output/wavefield_map_0.h5" ]; then
			REQ_ERROR="missing examples/studies/fullspace-40cube/output/wavefield_map_0.h5 (run forward.sh first)"
			return 1
		fi
		;;
	*)
		REQ_ERROR="unknown requirement '${req}'"
		return 1
		;;
	esac
	return 0
}

detect_inner_skip() {
	local suite="$1"
	local name="$2"
	local log_file="$3"
	if [ ! -r "${log_file}" ]; then
		echo "missing or unreadable test log ${log_file}"
		return 0
	fi
	if grep -Eq '(^SKIP:|[[:space:]]SKIP: |\[SKIP\]|Skipped:[[:space:]]*[1-9])' "${log_file}"; then
		echo "SKIP marker reported in log"
		return 0
	fi
	if [ "${suite}" = "unit" ] && { [ "${name}" = "pytest" ] || [ "${name}" = "cpp-preprocess-smoke" ]; }; then
		if grep -Eq '[1-9][0-9]* skipped' "${log_file}"; then
			echo "pytest reported skipped test(s)"
			return 0
		fi
		if grep -Eq 'no tests ran' "${log_file}" || ! grep -Eq '[1-9][0-9]* passed' "${log_file}"; then
			echo "pytest collected or passed zero tests"
			return 0
		fi
	fi
	if [ "${suite}" = "unit" ] && { [ "${name}" = "ctest-fp32" ] || [ "${name}" = "ctest-fp64" ]; }; then
		if grep -Eq '(\*\*\*Skipped|Not Run|[1-9][0-9]* skipped|Skipped\))' "${log_file}"; then
			echo "ctest reported skipped test(s)"
			return 0
		fi
	fi
	return 1
}

# Recursive snapshot of tmp/ across all nested subdirectories and files.
# Directories record relative path only (so creating and deleting a temporary
# child inside a pre-existing directory does not false-trigger on parent mtime),
# while non-directory entries record relative path, type, byte size, and mtime.
# Never swallows find errors: any missing tmp/ directory, permission error, or
# traversal failure returns non-zero so strict mode fails explicitly.
snapshot_tmp_tree() {
	local tmp_root="${PROJECT_ROOT}/tmp"
	if [ ! -d "${tmp_root}" ]; then
		echo "directory missing: ${tmp_root}" >&2
		return 1
	fi
	local dirs_out files_out
	if ! dirs_out="$(find "${tmp_root}" -mindepth 1 -type d -printf 'D\t%P\n')"; then
		return 1
	fi
	if ! files_out="$(find "${tmp_root}" -mindepth 1 ! -type d -printf 'F\t%P\t%y\t%s\t%T@\n')"; then
		return 1
	fi
	{
		if [ -n "${dirs_out}" ]; then
			printf '%s\n' "${dirs_out}"
		fi
		if [ -n "${files_out}" ]; then
			printf '%s\n' "${files_out}"
		fi
	} | LC_ALL=C sort
}

# Read-only sha256 snapshot of all git-tracked files so strict runs fail if any
# test accidentally modifies or deletes tracked repository data.
snapshot_tracked_files() {
	"${PYTHON_BIN}" - "${PROJECT_ROOT}" <<'PYEOF'
import hashlib
import os
import subprocess
import sys

root = sys.argv[1]
proc = subprocess.run(
    ["git", "-C", root, "--no-optional-locks", "ls-files", "-z"],
    capture_output=True,
    check=False,
)
if proc.returncode != 0:
    sys.stderr.write(
        proc.stderr.decode("utf-8", errors="replace").strip() or "git ls-files failed"
    )
    raise SystemExit(1)

entries = [
    item.decode("utf-8", errors="surrogateescape")
    for item in proc.stdout.split(b"\0")
    if item
]
entries.sort()
for rel in entries:
    full = os.path.join(root, rel)
    if os.path.islink(full):
        target = os.readlink(full)
        digest = hashlib.sha256(os.fsencode(target)).hexdigest()
        print(f"L\t{digest}\t{rel}")
    elif os.path.isfile(full):
        digest = hashlib.sha256()
        with open(full, "rb") as stream:
            for chunk in iter(lambda: stream.read(65536), b""):
                digest.update(chunk)
        print(f"F\t{digest.hexdigest()}\t{rel}")
    elif not os.path.exists(full):
        print(f"M\tMISSING\t{rel}")
    else:
        print(f"O\tOTHER\t{rel}")
PYEOF
}

# ── Execute selected entries ───────────────────────────────
if [ -L "${LOG_DIR}" ]; then
	echo "ERROR: refusing symlink log directory: ${LOG_DIR}" >&2
	exit 1
fi
mkdir -p -- "${LOG_DIR}"
if [ -L "${LOG_DIR}" ] || [ ! -d "${LOG_DIR}" ] || [ ! -O "${LOG_DIR}" ]; then
	echo "ERROR: invalid or unowned log directory: ${LOG_DIR}" >&2
	exit 1
fi
RUN_LOG_DIR="$(mktemp -d "${LOG_DIR}/run_${TIMESTAMP}_XXXXXX")"
RUN_ID="${RUN_LOG_DIR##*/run_}"
SUMMARY_FILE="${RUN_LOG_DIR}/summary_${RUN_ID}.txt"
mkdir -p "${PROJECT_ROOT}/tmp"

GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

TMP_BEFORE=""
TMP_AFTER=""
TMP_SNAPSHOT_OK=true
TMP_SNAPSHOT_ERR=""
TMP_ERR_FILE="${RUN_LOG_DIR}/tmp_snapshot_${RUN_ID}.err"
TRACKED_ERR_FILE="${RUN_LOG_DIR}/tracked_snapshot_${RUN_ID}.err"

cleanup_runner_err_files() {
	rm -f "${TMP_ERR_FILE}" "${TRACKED_ERR_FILE}"
}

on_runner_signal() {
	local code="$1"
	trap - INT TERM HUP EXIT
	cleanup_runner_err_files
	exit "${code}"
}

trap cleanup_runner_err_files EXIT
trap 'on_runner_signal 130' INT
trap 'on_runner_signal 143' TERM
trap 'on_runner_signal 129' HUP

if ! TMP_BEFORE="$(snapshot_tmp_tree 2>"${TMP_ERR_FILE}")"; then
	TMP_SNAPSHOT_OK=false
	TMP_SNAPSHOT_ERR="pre-run tmp/ inspection failed: $(tr '\n' ' ' <"${TMP_ERR_FILE}" | sed 's/[[:space:]]*$//')"
fi
rm -f "${TMP_ERR_FILE}"

if ! ${TMP_SNAPSHOT_OK} && ${STRICT}; then
	{
		echo "Run started: $(date)"
		echo "Project: ${PROJECT_ROOT}"
		echo "Mode: strict"
		echo -e "${RED}ERROR${NC}: ${TMP_SNAPSHOT_ERR}"
		echo "tmp/: ERROR (${TMP_SNAPSHOT_ERR})"
		echo "Summary: ${SUMMARY_FILE}"
	} | tee "${SUMMARY_FILE}"
	exit 1
fi

TRACKED_CHECK_ENABLED=false
TRACKED_BEFORE=""
TRACKED_AFTER=""
TRACKED_SNAPSHOT_OK=true
TRACKED_SNAPSHOT_ERR=""
if [ -e "${PROJECT_ROOT}/.git" ]; then
	TRACKED_CHECK_ENABLED=true
	if ! command -v git >/dev/null 2>&1; then
		TRACKED_SNAPSHOT_OK=false
		TRACKED_SNAPSHOT_ERR="git command not available for tracked-file inspection"
	elif ! git -C "${PROJECT_ROOT}" --no-optional-locks rev-parse --is-inside-work-tree >/dev/null 2>&1; then
		TRACKED_SNAPSHOT_OK=false
		TRACKED_SNAPSHOT_ERR="git rev-parse failed for ${PROJECT_ROOT}"
	elif ! TRACKED_BEFORE="$(snapshot_tracked_files 2>"${TRACKED_ERR_FILE}")"; then
		TRACKED_SNAPSHOT_OK=false
		TRACKED_SNAPSHOT_ERR="pre-run tracked-file inspection failed: $(tr '\n' ' ' <"${TRACKED_ERR_FILE}" | sed 's/[[:space:]]*$//')"
	fi
	rm -f "${TRACKED_ERR_FILE}"
fi

if ${TRACKED_CHECK_ENABLED} && ! ${TRACKED_SNAPSHOT_OK} && ${STRICT}; then
	{
		echo "Run started: $(date)"
		echo "Project: ${PROJECT_ROOT}"
		echo "Mode: strict"
		echo -e "${RED}ERROR${NC}: ${TRACKED_SNAPSHOT_ERR}"
		echo "tracked files: ERROR (${TRACKED_SNAPSHOT_ERR})"
		echo "Summary: ${SUMMARY_FILE}"
	} | tee "${SUMMARY_FILE}"
	exit 1
fi

TOTAL=0
PASSED=0
FAILED=0
SKIPPED=0
declare -a ORDERED_LABELS=()
declare -A RESULTS=()
declare -A REASONS=()

echo "Run started: $(date)" | tee "${SUMMARY_FILE}"
echo "Project: ${PROJECT_ROOT}" | tee -a "${SUMMARY_FILE}"
echo "Mode: $(${STRICT} && echo strict || echo allow-skip)" | tee -a "${SUMMARY_FILE}"
echo "Backend: ${BACKEND} (verification default: ${DEFAULT_VERIF_BACKEND})" | tee -a "${SUMMARY_FILE}"
echo "Selected: ${#SELECTED[@]} target(s)" | tee -a "${SUMMARY_FILE}"
echo "" | tee -a "${SUMMARY_FILE}"

cd "${PROJECT_ROOT}"

for entry in "${SELECTED[@]}"; do
	IFS='|' read -r suite name req desc cmd <<<"${entry}"
	label="${suite}:${name}"
	ORDERED_LABELS+=("${label}")
	TOTAL=$((TOTAL + 1))
	log_file="${RUN_LOG_DIR}/${suite}_${name}_${RUN_ID}.log"
	build_log="${RUN_LOG_DIR}/build_${suite}_${name}_${RUN_ID}.log"

	printf "[%d/%d] %-38s ... " "${TOTAL}" "${#SELECTED[@]}" "${label}" | tee -a "${SUMMARY_FILE}"

	if ! prepare_requirement "${req}" "${build_log}"; then
		if ${STRICT}; then
			echo -e "${RED}FAIL${NC} (${REQ_ERROR})" | tee -a "${SUMMARY_FILE}"
			RESULTS["${label}"]="FAIL"
			REASONS["${label}"]="${REQ_ERROR}"
			FAILED=$((FAILED + 1))
		else
			echo -e "${YELLOW}SKIP${NC} (${REQ_ERROR})" | tee -a "${SUMMARY_FILE}"
			RESULTS["${label}"]="SKIP"
			REASONS["${label}"]="${REQ_ERROR}"
			SKIPPED=$((SKIPPED + 1))
		fi
		continue
	fi

	start_sec=$(date +%s)
	set +e
	(
		cd "${PROJECT_ROOT}"
		eval "${cmd}"
	) >"${log_file}" 2>&1
	exit_code=$?
	set -e
	elapsed_sec=$(($(date +%s) - start_sec))

	if [ "${exit_code}" -eq 0 ]; then
		inner_skip_reason=""
		if inner_skip_reason="$(detect_inner_skip "${suite}" "${name}" "${log_file}")"; then
			if ${STRICT}; then
				echo -e "${RED}FAIL${NC} (${inner_skip_reason} in strict mode, ${elapsed_sec}s)" | tee -a "${SUMMARY_FILE}"
				echo "  Last 10 lines of ${log_file}:" | tee -a "${SUMMARY_FILE}"
				tail -10 "${log_file}" | sed 's/^/    /' | tee -a "${SUMMARY_FILE}"
				RESULTS["${label}"]="FAIL"
				REASONS["${label}"]="${inner_skip_reason}"
				FAILED=$((FAILED + 1))
			else
				echo -e "${YELLOW}SKIP${NC} (${inner_skip_reason}, ${elapsed_sec}s)" | tee -a "${SUMMARY_FILE}"
				RESULTS["${label}"]="SKIP"
				REASONS["${label}"]="${inner_skip_reason}"
				SKIPPED=$((SKIPPED + 1))
			fi
		else
			echo -e "${GREEN}PASS${NC} (${elapsed_sec}s)" | tee -a "${SUMMARY_FILE}"
			RESULTS["${label}"]="PASS"
			REASONS["${label}"]=""
			PASSED=$((PASSED + 1))
		fi
	else
		echo -e "${RED}FAIL${NC} (exit=${exit_code}, ${elapsed_sec}s)" | tee -a "${SUMMARY_FILE}"
		echo "  Last 10 lines of ${log_file}:" | tee -a "${SUMMARY_FILE}"
		tail -10 "${log_file}" | sed 's/^/    /' | tee -a "${SUMMARY_FILE}"
		RESULTS["${label}"]="FAIL"
		REASONS["${label}"]="exit=${exit_code}"
		FAILED=$((FAILED + 1))
	fi
done

if ${TMP_SNAPSHOT_OK}; then
	if ! TMP_AFTER="$(snapshot_tmp_tree 2>"${TMP_ERR_FILE}")"; then
		TMP_SNAPSHOT_OK=false
		TMP_SNAPSHOT_ERR="post-run tmp/ inspection failed: $(tr '\n' ' ' <"${TMP_ERR_FILE}" | sed 's/[[:space:]]*$//')"
	fi
	rm -f "${TMP_ERR_FILE}"
fi

TMP_STATUS="clean"
if ! ${TMP_SNAPSHOT_OK}; then
	TMP_STATUS="ERROR (${TMP_SNAPSHOT_ERR})"
elif [ "${TMP_BEFORE}" != "${TMP_AFTER}" ]; then
	TMP_STATUS="DIRTY (recursive diff detected in tmp/)"
fi

TRACKED_STATUS="clean"
if ${TRACKED_CHECK_ENABLED}; then
	if ${TRACKED_SNAPSHOT_OK}; then
		TRACKED_ERR_FILE="${RUN_LOG_DIR}/tracked_snapshot_${RUN_ID}.err"
		if ! TRACKED_AFTER="$(snapshot_tracked_files 2>"${TRACKED_ERR_FILE}")"; then
			TRACKED_SNAPSHOT_OK=false
			TRACKED_SNAPSHOT_ERR="post-run tracked-file inspection failed: $(tr '\n' ' ' <"${TRACKED_ERR_FILE}" | sed 's/[[:space:]]*$//')"
		fi
		rm -f "${TRACKED_ERR_FILE}"
	fi
	if ! ${TRACKED_SNAPSHOT_OK}; then
		TRACKED_STATUS="ERROR (${TRACKED_SNAPSHOT_ERR})"
	elif [ "${TRACKED_BEFORE}" != "${TRACKED_AFTER}" ]; then
		TRACKED_STATUS="DIRTY (tracked files modified during test run)"
	fi
fi

echo "" | tee -a "${SUMMARY_FILE}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "${SUMMARY_FILE}"
echo " SUMMARY" | tee -a "${SUMMARY_FILE}"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" | tee -a "${SUMMARY_FILE}"
for label in "${ORDERED_LABELS[@]}"; do
	result="${RESULTS[${label}]}"
	reason="${REASONS[${label}]:-}"
	suffix=""
	if [ -n "${reason}" ]; then
		suffix=" (${reason})"
	fi
	case "${result}" in
	PASS) echo -e "  ${GREEN}[PASS]${NC} ${label}${suffix}" | tee -a "${SUMMARY_FILE}" ;;
	FAIL) echo -e "  ${RED}[FAIL]${NC} ${label}${suffix}" | tee -a "${SUMMARY_FILE}" ;;
	SKIP) echo -e "  ${YELLOW}[SKIP]${NC} ${label}${suffix}" | tee -a "${SUMMARY_FILE}" ;;
	esac
done
echo "" | tee -a "${SUMMARY_FILE}"
echo "Total: ${TOTAL}  |  Passed: ${PASSED}  |  Failed: ${FAILED}  |  Skipped: ${SKIPPED}" | tee -a "${SUMMARY_FILE}"
echo "tmp/: ${TMP_STATUS}" | tee -a "${SUMMARY_FILE}"
if ${TMP_SNAPSHOT_OK} && [ "${TMP_STATUS}" != "clean" ]; then
	echo "tmp/ recursive diff:" | tee -a "${SUMMARY_FILE}"
	comm -13 <(printf '%s\n' "${TMP_BEFORE}") <(printf '%s\n' "${TMP_AFTER}") | sed 's/^/  + /' | tee -a "${SUMMARY_FILE}"
	comm -23 <(printf '%s\n' "${TMP_BEFORE}") <(printf '%s\n' "${TMP_AFTER}") | sed 's/^/  - /' | tee -a "${SUMMARY_FILE}"
fi
if ${TRACKED_CHECK_ENABLED}; then
	echo "tracked files: ${TRACKED_STATUS}" | tee -a "${SUMMARY_FILE}"
	if ${TRACKED_SNAPSHOT_OK} && [ "${TRACKED_STATUS}" != "clean" ]; then
		echo "tracked files modified:" | tee -a "${SUMMARY_FILE}"
		{
			comm -13 <(printf '%s\n' "${TRACKED_BEFORE}") <(printf '%s\n' "${TRACKED_AFTER}")
			comm -23 <(printf '%s\n' "${TRACKED_BEFORE}") <(printf '%s\n' "${TRACKED_AFTER}")
		} | cut -f3 | LC_ALL=C sort -u | sed 's/^/  M /' | tee -a "${SUMMARY_FILE}"
	fi
fi
echo "Logs: ${RUN_LOG_DIR}/" | tee -a "${SUMMARY_FILE}"
echo "Summary: ${SUMMARY_FILE}" | tee -a "${SUMMARY_FILE}"
echo "Run finished: $(date)" | tee -a "${SUMMARY_FILE}"

if [ "${FAILED}" -gt 0 ]; then
	exit 1
fi
if ${STRICT} && [ "${SKIPPED}" -gt 0 ]; then
	exit 1
fi
if ${STRICT} && [ "${PASSED}" -eq 0 ]; then
	exit 1
fi
if [ "${TMP_STATUS}" != "clean" ]; then
	exit 1
fi
if ${TRACKED_CHECK_ENABLED} && [ "${TRACKED_STATUS}" != "clean" ]; then
	exit 1
fi
exit 0
