#!/bin/bash
# L-07 毒化对拍（数据行，跳过含 ws_poison 标记的首行注释）
set -uo pipefail
OUT=/tmp/vm3-L-07/poison_dump
echo "=== 数据行（tail -n +2）逐字节对拍 ==="
for f in m33_zero m33_nan m33_1e30; do
  h=$(tail -n +2 "$OUT/$f.txt" | sha256sum | cut -d' ' -f1)
  echo "$f  data_sha256=$h  $(tail -n +2 "$OUT/$f.txt" | wc -l) 行"
done
echo
for pair in "m33_zero m33_nan" "m33_zero m33_1e30" "m33_nan m33_1e30"; do
  set -- $pair
  if cmp -s <(tail -n +2 "$OUT/$1.txt") <(tail -n +2 "$OUT/$2.txt"); then
    echo "cmp(data) $1 vs $2 : IDENTICAL"
  else
    echo "cmp(data) $1 vs $2 : DIFF"
  fi
done
echo
echo "=== NaN 是否出现在任何输出里（应为 0 行）==="
grep -c "nan\|NaN\|inf" "$OUT"/m33_nan.txt || true
echo "=== m33_nan 的 solution/residuals 全量 ==="
cat "$OUT/m33_nan.txt"
