#!/usr/bin/env bash
# VP-206: run dump-enabled CPU sim. Args are passed through (e.g. --m=128 --n=64 ... --dump=DIR)
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
export LD_LIBRARY_PATH="$A/lib64:$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/tools/simulator/Ascend910B1/lib:${LD_LIBRARY_PATH:-}"
OUT=/tmp/vm3-VP-206-dump/build
cd "$OUT" || exit 2
trap '' XFSZ
ulimit -f $(( 512 * 1024 )) 2>/dev/null || true
./app_dump "$@" 2>&1 | grep -v "TmSim"
RC=${PIPESTATUS[0]}
rm -rf "$OUT/npuchk"
exit "$RC"
