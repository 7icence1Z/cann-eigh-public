#!/bin/bash
# run_bits.sh <app> <m> <n> <tag> —— 单次运行，落日志并摘取 result/errpos/bits
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
APP="$1"; M="$2"; N="$3"; TAG="$4"
EV=/home/wzh/go/verimode3/instances/VP-303/evidence
cd /tmp/vm3-VP-303-bits || exit 2
ulimit -f $((512*1024)) 2>/dev/null || true
"./$APP" --m="$M" --n="$N" --k=4 --batch=1 --cores=1 > "$EV/${TAG}.log" 2>&1
echo "rc=$?"
grep -E '^\[(result|errpos|Cerr)\]' "$EV/${TAG}.log"
grep '^\[bits\]' "$EV/${TAG}.log" | md5sum
rm -rf npuchk
