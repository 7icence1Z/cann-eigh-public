#!/bin/bash
# 只运行已编译好的 app_cpu（复用 build-probe，避免每实验重编译）
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
APP="${APP:-/tmp/vm3-L-14/build-probe/app_cpu}"
cd "$(dirname "$APP")" || exit 2
trap '' XFSZ
ulimit -f $(( 512 * 1024 )) 2>/dev/null || true
"$APP" "$@" 2>&1 | grep -v TmSim
