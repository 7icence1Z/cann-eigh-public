#!/usr/bin/env bash
# board.sh — verimode3 一屏观测（P0 版；VP-29 会验证"延迟<30s"的正式版）
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "═══ $(date '+%F %T') ═══"
echo "— 资源 —"
python3 tools/res_gate.py --json 2>/dev/null | sed 's/,/ /g'

echo "— 实例 —"
printf "%-8s %-9s %-10s %-9s %s\n" VP 状态 判决 证据数 最近活动
for d in instances/VP-*; do
  [ -d "$d" ] || continue
  vp=$(basename "$d")
  st=$(sqlite3 state/orchestrator.db "SELECT status FROM vp_state WHERE vp='$vp'" 2>/dev/null)
  vd=$(sqlite3 state/orchestrator.db "SELECT verdict FROM vp_state WHERE vp='$vp'" 2>/dev/null)
  ev=$(ls "$d/evidence" 2>/dev/null | wc -l)
  last=$(find "$d" -type f -newermt "-5 minutes" 2>/dev/null | wc -l)
  printf "%-8s %-9s %-10s %-9s %s 个文件/5min\n" "$vp" "${st:-—}" "${vd:-—}" "$ev" "$last"
done

echo "— 进程 —"
echo "reasonix: $(ps -eo args | grep 'reasonix run' | grep -v grep | wc -l)   worker: $(ps -eo args | grep 'submit/worker.py' | grep -v grep | wc -l)"

echo "— 串行提交队列 —"
python3 submit/worker.py --status 2>/dev/null | head -8

echo "— 通道租约 —"
python3 gate/lease.py stats 2>/dev/null | tail -4
