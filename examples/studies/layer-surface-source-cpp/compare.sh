#!/usr/bin/env bash
# End-to-end pure C++ surface-source layered half-space pipeline + PyFK [0, 2) s verification.
set -euo pipefail

CASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${CASE_DIR}/../../.." && pwd)"
PYFK_PYTHON="${PYFK_PYTHON:-${PROJECT_ROOT}/examples/canonical/layer/.venv/bin/python}"

bash "${CASE_DIR}/run.sh"

if [ ! -x "${PYFK_PYTHON}" ]; then
	echo "ERROR: PyFK environment not found at ${PYFK_PYTHON}" >&2
	exit 1
fi

bash "${CASE_DIR}/compare_theory.sh"
