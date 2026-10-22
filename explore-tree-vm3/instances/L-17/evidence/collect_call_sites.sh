#!/usr/bin/env bash
# L-17 criterion 1: 静态调用点清单（每行含行号），与动态计数相互印证
set -u
SRC=/tmp/vm3-L-17/lstsq/submit/code/op_kernel/linalg_lstsq.cpp
OUT=/home/wzh/go/verimode3/instances/L-17/evidence/call_sites.txt
{
  echo "# source: $SRC"
  echo "# sha256: $(sha256sum "$SRC" | awk '{print $1}')"
  echo "# lines: $(wc -l < "$SRC")"
  echo
  echo "## grep -c DataCopyPad  (含 2 行注释 + 1 处 DataCopyPadExtParams + 18 处调用)"
  grep -c "DataCopyPad" "$SRC"
  echo
  echo "## grep -n DataCopyPad"
  grep -n "DataCopyPad" "$SRC"
  echo
  echo "## DataCopyPad( 实际调用数（排除注释行）"
  grep -n "DataCopyPad(" "$SRC" | grep -v "://" | wc -l
  echo
  echo "## 分段统计（按源码行区间）"
  for r in "108 132 T_A" "135 159 T_B" "162 249 QR" "252 273 BS" "275 284 SOL" "287 327 RES"; do
    set -- $r
    a=$1; b=$2; name=$3
    cnt=$(awk -v a="$a" -v b="$b" 'NR>=a && NR<=b && /DataCopyPad\(/ && $0 !~ /^[[:space:]]*\/\//' "$SRC" | wc -l)
    echo "$name lines[$a,$b] call_sites=$cnt"
  done
} > "$OUT" 2>&1
cat "$OUT"
