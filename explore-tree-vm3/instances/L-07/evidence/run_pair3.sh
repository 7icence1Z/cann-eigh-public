#!/bin/bash
# L-07 判据3 加固：3 个 seed × {m=32, m=33}，同一二进制
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
export LD_LIBRARY_PATH="$RP:${LD_LIBRARY_PATH:-}"
cd /tmp/vm3-L-07/buildA || exit 2
echo "binary: $(sha256sum app_cpu | cut -c1-16)"
for seed in 20261017 1 2; do
  for mm in 32 33; do
    line=$(./app_cpu --m=$mm --n=16 --k=4 --batch=1 --cores=1 --seed=$seed --retries=1 2>&1 | grep "\[result\]")
    echo "seed=$seed m=$mm mMp=$(( (mm + 7) / 8 * 8 )) | $line"
  done
done
