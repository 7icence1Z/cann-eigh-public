#!/bin/bash
# pull-results.sh — 拉最近 N 条提交的逐 case 结果（只读操作）
#
# 用法: bash pull-results.sh [N=2]
# 产出: 列表（ID/时间/状态）+ 每条提交的逐 case（cid/time/pr/status），
#       同时落盘 workflow-v1/records/results-<月日-时分>.txt
set -u
N=${1:-2}
WF=/home/wzh/go/cannjudge/workflow-v1
BOT_WIN='C:\Users\汪子恒\cannjudge-bot'

echo "== [1/2] 最近 $N 条提交 =="
OUT_LIST=$(powershell.exe -NoProfile -Command "Set-Location '${BOT_WIN}'; node query_list.js ${N}" 2>&1 | tr -d '\r')
echo "$OUT_LIST"

IDS=$(echo "$OUT_LIST" | grep -oE '[0-9a-f]{24}' | head -"$N")
if [[ -z "$IDS" ]]; then
  echo "未取到提交 ID——检查 query_list.js / 登录态"; exit 1
fi

echo ""
echo "== [2/2] 逐 case 结果 =="
ARGS=$(echo "$IDS" | tr '\n' ' ')
mkdir -p "$WF/records"
powershell.exe -NoProfile -Command "Set-Location '${BOT_WIN}'; node query_many.js ${ARGS}" 2>&1 | tr -d '\r' \
  | tee "$WF/records/results-$(date +%m%d-%H%M).txt"
