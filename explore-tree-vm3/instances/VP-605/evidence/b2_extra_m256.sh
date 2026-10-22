#!/usr/bin/env bash
# 额外覆盖：mA>=256 走 w 的标量 A 分支（site 2），验证该分支的双字化不破坏数值。
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
OUT=/tmp/vm3-VP-605-tau2f/extra; mkdir -p "$OUT"
for pair in "base:/tmp/vm3-VP-605base-build" "var:/tmp/vm3-VP-605t2f-build"; do
  t="${pair%%:*}"; d="${pair#*:}"
  ( cd "$d" && ./app_cpu --m=256 --n=64 --k=4 --batch=1 --cores=1 --seed=7 --retries=1 2>&1 \
      | grep -E "^\[result\]|^\[summary\]" | sed "s/^/[$t]/" ) | tee "$OUT/m256_$t.log"
done
