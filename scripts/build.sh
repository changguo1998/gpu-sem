#!/usr/bin/env bash
# ===========================================================================
# scripts/build.sh — gpu-sem build helper
# ===========================================================================
#
# Builds gpu-sem executables. Auto-detects MPI and CUDA availability.
#
# Usage:
#   scripts/build.sh                           # build all, auto-detect backend
#   scripts/build.sh --backend cpu             # CPU only
#   scripts/build.sh --backend cuda            # CPU + CUDA
#   scripts/build.sh --debug                   # diagnostic FP32 build + tests (build-debug/, bin-debug/)
#   scripts/build.sh --double                  # FP64 Release build (build-fp64/, bin-fp64/)
#   scripts/build.sh --debug --double          # FP64 Debug build + tests (build-debug-fp64/, bin-debug-fp64/)
#   scripts/build.sh --clean                   # clean selected build
#   scripts/build.sh --target sem_solver_elastic_mpi  # single target
#
# Options:
#   --backend cpu|cuda    Device backend (default: auto-detect)
#   --target TARGET       Build a specific target
#   --debug               Compile diagnostic code and tests
#   --double | --fp64     Use FP64 for forward solvers (build-fp64/, bin-fp64/)
#   --fp32                Use FP32 for forward solvers (default: build/, bin/)
#   --clean               Remove selected build directory and rebuild
#   -j N                  Parallel jobs (default: nproc)
#   -h, --help            Show this help
# ===========================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BACKEND="auto"
TARGET=""
CLEAN=false
DEBUG_MODE=OFF
TESTS_MODE=OFF
DOUBLE_PRECISION=OFF

# ── Colors ────────────────────────────────────────────────────────────────

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

# ── Help ──────────────────────────────────────────────────────────────────

usage() {
	local code="${1:-0}"
	cat <<EOF
Usage: $0 [--backend BACKEND] [--target TARGET] [--debug] [--tests] [--double|--fp64|--fp32] [--clean] [-j N]

Options:
  --backend cpu|cuda    Device backend (default: auto-detect)
  --target TARGET       Build a specific target (e.g. sem_solver_elastic_mpi)
  --debug               Compile diagnostic code and tests (adds -debug suffix)
  --tests               Build C++/CUDA unit tests (enabled automatically by --debug)
  --double, --fp64      Use FP64 for forward solvers (adds -fp64 suffix)
  --fp32                Use FP32 for forward solvers (default)
  --clean               Remove selected build directory and rebuild
  -j N                  Parallel jobs (default: \$(nproc))
  -h, --help            Show this help

Output directories:
  Release FP32 (default):  build/            -> bin/
  Debug   FP32 (--debug):  build-debug/      -> bin-debug/
  Release FP64 (--fp64):   build-fp64/       -> bin-fp64/
  Debug   FP64:            build-debug-fp64/ -> bin-debug-fp64/

Examples:
  $0                                     # build all, auto-backend (FP32 Release)
  $0 --backend cpu                       # CPU only (FP32 Release)
  $0 --backend cuda                      # CPU + CUDA (FP32 Release)
  $0 --debug                             # diagnostic FP32 build + tests
  $0 --fp64                              # FP64 Release build (build-fp64/, bin-fp64/)
  $0 --debug --fp64                      # FP64 Debug build + tests (build-debug-fp64/, bin-debug-fp64/)
  $0 --clean                             # clean rebuild
  $0 --target sem_solver_elastic_mpi     # single target
EOF
	exit "$code"
}

# ── Configure ─────────────────────────────────────────────────────────────

configure() {
	local backend="${1:-CPU}"
	local precision_label="FP32"
	if [ "$DOUBLE_PRECISION" = "ON" ]; then
		precision_label="FP64"
	fi
	echo -e "${YELLOW}Configuring CMake (SEM_DEVICE_BACKEND=${backend}, precision=${precision_label}, build=${BUILD_DIR}, bin=${BIN_DIR})...${NC}"

	# Resolve Spack package prefixes for cmake (spack load sets env
	# but cmake find_package needs explicit hints).
	local spack_prefixes=""
	if command -v spack &>/dev/null; then
		local hdf5_root mpix_root eigen_root metis_root
		hdf5_root=$(spack location -i hdf5 2>/dev/null || echo "")
		mpix_root=$(spack location -i openmpi 2>/dev/null || echo "")
		eigen_root=$(spack location -i eigen 2>/dev/null || echo "")
		metis_root=$(spack location -i metis 2>/dev/null || echo "")
		[ -n "$hdf5_root" ] && spack_prefixes="${hdf5_root};${spack_prefixes}"
		[ -n "$mpix_root" ] && spack_prefixes="${mpix_root};${spack_prefixes}"
		[ -n "$eigen_root" ] && spack_prefixes="${eigen_root};${spack_prefixes}"
		[ -n "$metis_root" ] && spack_prefixes="${metis_root};${spack_prefixes}"
	fi

	# Reuse an existing sibling Catch2 source tree to keep independent offline debug builds fast.
	local catch2_src="${BUILD_DIR}/_deps/catch2-src"
	local catch2_subbuild="${BUILD_DIR}/_deps/catch2-subbuild"
	if [ "$TESTS_MODE" = "ON" ] && [ ! -d "$catch2_src" ]; then
		local sibling_src
		for sibling_src in \
			"${PROJECT_ROOT}/build-debug/_deps/catch2-src" \
			"${PROJECT_ROOT}/build-debug-fp64/_deps/catch2-src"; do
			if [ -d "$sibling_src" ]; then
				mkdir -p "${BUILD_DIR}/_deps"
				cp -a "$sibling_src" "$catch2_src"
				echo -e "${YELLOW}Seeded Catch2 sources from ${sibling_src}${NC}"
				break
			fi
		done
	fi

	local cmake_args=(-B "$BUILD_DIR" -DSEM_DEVICE_BACKEND="$backend" -DDEBUG="$DEBUG_MODE" -DBUILD_TESTING="$TESTS_MODE" -DSEM_ENABLE_DIAGNOSTICS="$DEBUG_MODE" -DSEM_DOUBLE_PRECISION="$DOUBLE_PRECISION" -DSEM_RUNTIME_OUTPUT_DIRECTORY="$BIN_DIR")
	if [ -d "$catch2_src" ] && [ ! -d "$catch2_subbuild" ]; then
		cmake_args+=(-DFETCHCONTENT_SOURCE_DIR_CATCH2="$catch2_src")
	fi
	if [ -n "$spack_prefixes" ]; then
		cmake_args+=(-DCMAKE_PREFIX_PATH="$spack_prefixes")
	fi

	cmake "${cmake_args[@]}" -S "$PROJECT_ROOT"
}

# ── Main ──────────────────────────────────────────────────────────────────

# Parse options
while [ $# -gt 0 ]; do
	case "$1" in
	-h | --help) usage 0 ;;
	--backend)
		[ $# -ge 2 ] || { echo -e "${RED}Missing value for --backend${NC}" >&2; usage 1; }
		case "$2" in
		cpu | c) BACKEND="CPU" ;;
		cuda | gpu | g) BACKEND="CUDA" ;;
		*)
			echo -e "${RED}Unknown backend: $2${NC}" >&2
			exit 1
			;;
		esac
		shift 2
		;;
	--target)
		[ $# -ge 2 ] || { echo -e "${RED}Missing value for --target${NC}" >&2; usage 1; }
		TARGET="$2"
		shift 2
		;;
	--double | --fp64)
		DOUBLE_PRECISION=ON
		shift
		;;
	--fp32)
		DOUBLE_PRECISION=OFF
		shift
		;;
	--debug)
		DEBUG_MODE=ON
		TESTS_MODE=ON
		shift
		;;
	--tests)
		TESTS_MODE=ON
		shift
		;;
	--clean)
		CLEAN=true
		shift
		;;
	-j)
		[ $# -ge 2 ] || { echo -e "${RED}Missing value for -j${NC}" >&2; usage 1; }
		JOBS="$2"
		shift 2
		;;
	-*)
		echo -e "${RED}Unknown option: $1${NC}" >&2
		usage 1
		;;
	*)
		echo -e "${RED}Unexpected argument: $1${NC}" >&2
		usage 1
		;;
	esac
done

JOBS="${JOBS:-$(nproc)}"
DIR_SUFFIX=""
if [ "$DEBUG_MODE" = "ON" ]; then
	DIR_SUFFIX="${DIR_SUFFIX}-debug"
fi
if [ "$DOUBLE_PRECISION" = "ON" ]; then
	DIR_SUFFIX="${DIR_SUFFIX}-fp64"
fi
BUILD_DIR="${PROJECT_ROOT}/build${DIR_SUFFIX}"
BIN_DIR="${PROJECT_ROOT}/bin${DIR_SUFFIX}"

PRECISION_LABEL="FP32"
if [ "$DOUBLE_PRECISION" = "ON" ]; then
	PRECISION_LABEL="FP64"
fi

if $CLEAN; then
	echo -e "${YELLOW}Cleaning build directory...${NC}"
	rm -rf "$BUILD_DIR"
fi

# Configure every invocation so DEBUG/backend changes cannot reuse stale targets.
if [ "$BACKEND" = "auto" ]; then
	if command -v nvcc &>/dev/null || [ -n "${CUDACXX:-}" ]; then
		BACKEND="CUDA"
	else
		BACKEND="CPU"
	fi
fi
configure "$BACKEND"

# Build
if [ -n "$TARGET" ]; then
	echo -e "${YELLOW}Building target: ${TARGET}${NC}"
	cmake --build "$BUILD_DIR" --target "$TARGET" -j "$JOBS"
	echo ""
	echo -e "${GREEN}Done. Binary at: ${BIN_DIR}/${TARGET}${NC}"
	echo "  Run: source scripts/env.sh"
else
	echo -e "${YELLOW}Building all targets...${NC}"
	cmake --build "$BUILD_DIR" -j "$JOBS"
	echo ""
	echo -e "${GREEN}=== Build complete (${PRECISION_LABEL}) ===${NC}"
	echo "  Build dir: ${BUILD_DIR}"
	echo "  Bin dir:   ${BIN_DIR}"
	echo ""

	if [ -d "${BIN_DIR}" ]; then
		echo "Built executables in ${BIN_DIR}:"
		ls -1 "${BIN_DIR}/" 2>/dev/null | while read -r f; do
			printf "  %s\n" "$f"
		done
	fi

	echo ""
	echo "To set up your shell:"
	echo "  source scripts/env.sh"
	echo ""
	echo "To run a solver:"
	echo "  scripts/solver.sh"
fi
