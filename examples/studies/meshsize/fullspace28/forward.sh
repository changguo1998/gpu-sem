#!/usr/bin/env bash
set -euo pipefail
case_dir=$(cd "$(dirname "$0")" && pwd)
exec bash "$case_dir/../../../_shared/run_forward.sh" "$case_dir" "$@"
