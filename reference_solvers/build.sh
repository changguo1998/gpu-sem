#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
deps=${REFERENCE_SOLVER_PYTHON:-../.venv/bin/python}
if [[ ! -x "$deps" ]]; then
    echo "ERROR: Python interpreter not found at $deps (set REFERENCE_SOLVER_PYTHON)" >&2
    exit 1
fi
"$deps" -m venv --without-pip .venv
site=$(.venv/bin/python -c "import site; print(site.getsitepackages()[0])")
printf "%s\n" "$PWD/PyFK" "$PWD/SeisCL/SeisCL/analytical" > "$site/00-solvers.pth"
"$deps" -c "import site; print(site.getsitepackages()[0])" > "$site/layer.pth"
cd PyFK
../.venv/bin/python - <<\PY
from setuptools import setup
import setup_cython
settings = {}
setup_cython.build(settings)
setup(name="pyfk", packages=["pyfk"], script_args=["build_ext", "--inplace"], **settings)
PY
