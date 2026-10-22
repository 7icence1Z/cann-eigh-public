#!/bin/bash
# L-12 单次运行封装：补齐 CANN 环境后跑已编译的 app_cpu
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
OUTDIR=${OUTDIR:-/tmp/vm3-L-12/build-mix}
cd "$OUTDIR" || exit 2
./app_cpu "$@" 2>&1 | grep -v TmSim
exit ${PIPESTATUS[0]}
