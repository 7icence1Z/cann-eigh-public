#!/usr/bin/env bash
# run_dump.sh <build-dir> <dump-dir> [app args...]
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
export LD_LIBRARY_PATH="$A/lib64:$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/tools/simulator/Ascend910B1/lib:${LD_LIBRARY_PATH:-}"
B="$1"; D="$2"; shift 2
mkdir -p "$D"
cd "$B" || exit 2
trap '' XFSZ
ulimit -f $(( 512 * 1024 )) 2>/dev/null || true
./app_dump "--dump=$D" "$@" 2>&1 | grep -v "TmSim"
RC=${PIPESTATUS[0]}
rm -rf "$B/npuchk"
exit "$RC"
