#!/bin/bash
# L-16 runner: source CANN env then run app_cpu with given args
# usage: bash run_case.sh <app_path> <cwd> <args...>
set -uo pipefail
APP="$1"; WD="$2"; shift 2
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
mkdir -p "$WD"
cd "$WD" || exit 2
exec "$APP" "$@"
