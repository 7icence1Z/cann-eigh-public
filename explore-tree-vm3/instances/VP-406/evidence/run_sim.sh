#!/usr/bin/env bash
# VP-406 仿真运行器：补 LD_LIBRARY_PATH 后直接执行 app_cpu（等价 harness 的 [3/3] 段）。
# 用法：run_sim.sh <out_dir> [app_cpu args...]
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
export LD_LIBRARY_PATH="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib:${LD_LIBRARY_PATH:-}"
OUT="$1"; shift
cd "$OUT" || exit 2
./app_cpu "$@" 2>&1 | grep -v "TmSim"
exit "${PIPESTATUS[0]}"
