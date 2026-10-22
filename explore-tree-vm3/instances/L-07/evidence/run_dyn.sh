#!/bin/bash
# L-07 动态索引守卫：构建 /tmp/vm3-L-07/dyn 并跑 m=32 / m=33
set -uo pipefail
export LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-07/buildD
cd /tmp/vm3-L-07/dyn || exit 2
bash local/cpu_sim/build_and_run_lstsq.sh --build-only 2>&1 | tail -5
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
export LD_LIBRARY_PATH="$RP:${LD_LIBRARY_PATH:-}"
cd /tmp/vm3-L-07/buildD || exit 2
echo "kernel_md5(dyn)=$(md5sum /tmp/vm3-L-07/dyn/submit/code/op_kernel/linalg_lstsq.cpp | cut -d' ' -f1)"
for mm in 32 33; do
  echo "=== m=$mm n=16 k=4 ==="
  ./app_cpu --m=$mm --n=16 --k=4 --batch=1 --cores=1 --seed=20261017 --retries=1 2>&1 | grep -v "TmSim\|LOG_WARNING"
done
