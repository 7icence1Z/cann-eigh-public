#!/bin/bash
# L-20 driver v3：落完整输出 + 真实 exit_code 到 instances/L-20/evidence/
# 用法: bash /tmp/vm3-L-20/run_cases.sh <case-label> <app-args...>
set -uo pipefail
S=/tmp/vm3-L-20/lstsq
LABEL="$1"; shift
EV=/home/wzh/go/verimode3/instances/L-20/evidence
mkdir -p "$EV"
LOG="$EV/case-$LABEL.log"
{
  echo "### host: $(hostname)  date: $(date -Is)"
  echo "### kernel_src: $S/submit/code/op_kernel/linalg_lstsq.cpp"
  echo "### cmd: bash $S/local/cpu_sim/build_and_run_lstsq.sh $*"
  echo "### ---- raw output begin ----"
} > "$LOG"
bash "$S/local/cpu_sim/build_and_run_lstsq.sh" "$@" >> "$LOG" 2>&1
RC=$?
{
  echo "### ---- raw output end ----"
  echo "### exit_code=$RC"
} >> "$LOG"
echo "== label=$LABEL exit_code=$RC"
grep -n "^\[cfg\]\|^\[result\]\|^\[summary\]" "$LOG"
echo "-- boundary marker count (ReportTensorSizeOverflow|SIGABRT|AddressSanitizer|runtime error|out of bounds|Segmentation) --"
grep -c -i "ReportTensorSizeOverflow\|SIGABRT\|AddressSanitizer\|runtime error\|out of bounds\|Segmentation" "$LOG"
exit 0
