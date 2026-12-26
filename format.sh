#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
cd "$ROOT"
export ROOT

# load env
source "$ROOT/.venv/bin/activate"
source "$HOME/.spack/share/spack/setup-env.sh"
spack load llvm

# find target files
SKIP_DIRS=(.venv '*.pyfk-venv' '*.egg-info' __pycache__ .pytest_cache .ruff_cache
	build 'build-*' build-debug build-install build_mpi build_test build_tmp build.bak bin 'bin-*' bin-debug CMakeFiles
	.git .pi .pi-subagents
	tmp reference_solvers
	log output .build wavefields vtk partitions external_reference_codes)
SKIP_EXPR=()
for d in "${SKIP_DIRS[@]}"; do SKIP_EXPR+=(-path "*/$d" -prune -o); done
ALL_TMP=$(mktemp)
trap 'rm -rf "$ALL_TMP"' EXIT
find . "${SKIP_EXPR[@]}" -type f -print >"$ALL_TMP"

echo "plan to format $(cat "$ALL_TMP" | wc -l) files"

# per-file dispatch
fmt() {
	local p="$1"
	[ ! -f "$p" ] && return
	# echo "formatting $p ..."
	case "$(basename "$p")" in
	*.py) ruff format "$p" >/dev/null ;;
	*.md) mdformat "$p" >/dev/null ;;
	*.c | *.cpp | *.h | *.hh | *.hpp | *.cu | *.cuh) clang-format -i -style=file "$p" ;;
	CMakeLists.txt | *.cmake) cmake-format -i "$p" >/dev/null ;;
	*.toml)
		if command -v taplo >/dev/null 2>&1; then
			taplo format "$p" >/dev/null
		fi
		;;
	*) ;;
	esac
}
export -f fmt

parallel -j 16 fmt :::: "$ALL_TMP"
