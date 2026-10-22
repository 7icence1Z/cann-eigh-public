#!/bin/bash
# run3.sh <m> <n> <tag>  —— 同一二进制跑 3 次，落日志并比对 [bits] 行
set -uo pipefail
M="$1"; N="$2"; TAG="$3"
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
EV=/home/wzh/go/verimode3/instances/VP-204/evidence
cd /tmp/vm3-VP-204-bits || exit 2
ulimit -f $((512*1024)) 2>/dev/null || true
for i in 1 2 3; do
  ./app_bits --m="$M" --n="$N" --k=4 --batch=1 --cores=1 > "$EV/rep3_${TAG}_$i.log" 2>&1
  rc=$?
  echo "run$i rc=$rc"
  grep -E '^\[(result|errpos)\]' "$EV/rep3_${TAG}_$i.log"
  grep '^\[bits\]' "$EV/rep3_${TAG}_$i.log" | md5sum
done
rm -rf npuchk
