#!/bin/bash
# 复用已编译的 app_cpu，按参数跑一次并保存日志（需 CANN 运行时环境）
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
OUT="$1"; shift
LOG="$1"; shift
cd "$OUT" || exit 2
trap '' XFSZ
ulimit -f $(( 512 * 1024 )) 2>/dev/null || true
./app_cpu "$@" > "$LOG" 2>&1
RC=$?
grep -E "\[cfg\]|\[result\]|\[summary\]|SIGSEGV" "$LOG" | head -12
exit "$RC"
