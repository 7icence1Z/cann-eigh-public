#!/bin/bash
# 运行 /tmp 探针（复用 cann set_env.sh 的完整 LD_LIBRARY_PATH）
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
export LD_LIBRARY_PATH=/home/wzh/go/ascend/cann-9.0.0/x86_64-linux/lib64:${LD_LIBRARY_PATH:-}
cd /tmp/vm3-VP-110-harness || exit 2
exec ./app_cpu_partial "$@"
