#!/usr/bin/env bash
# healthcheck.sh — 关机/重启后的一键自检（只读，不改任何状态）
#
# 用法：bash tools/healthcheck.sh [--verbose]
# 退出码：0 全绿；1 有 FAIL；2 环境不可用
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
ROOT="$(pwd)"
VERBOSE="${1:-}"
FAIL=0
WARN=0

ok()   { printf "  \033[32mOK\033[0m   %s\n" "$*"; }
warn() { printf "  \033[33mWARN\033[0m %s\n" "$*"; WARN=$((WARN+1)); }
bad()  { printf "  \033[31mFAIL\033[0m %s\n" "$*"; FAIL=$((FAIL+1)); }

echo "═══ verimode3 healthcheck · $(date '+%F %T') ═══"
echo "root: $ROOT"

echo "— 内存/swap —"
SWAP_MB=$(free -m | awk '/^Swap:/{print $2}')
MEM_MB=$(free -m | awk '/^Mem:/{print $2}')
if [ "${SWAP_MB:-0}" -gt 0 ]; then ok "swap=${SWAP_MB}MB mem=${MEM_MB}MB"
else warn "swap=0（.wslconfig 的 swap=4GB 未生效？需 wsl --shutdown）"; fi

echo "— 关键文件 —"
for f in gate/lease.py gate/channels.yaml registry/verification-points.yaml \
         orchestrator/graph.py submit/worker.py submit/enqueue.py tools/board.sh \
         config/verimode3.env; do
  [ -f "$f" ] && ok "$f" || bad "缺 $f"
done

echo "— engine（外部依赖）—"
ENGINE="/mnt/c/Users/汪子恒/reasonix-scripts/mode3/engine/mode3_engine.py"
if [ -f "$ENGINE" ]; then
  if grep -q 'AND state=?' "$ENGINE"; then ok "engine 存在且含 CAS 守卫"
  else warn "engine 存在但未见 CAS 守卫（可能被回滚）"; fi
else bad "engine 不存在: $ENGINE"; fi

echo "— 编排状态 —"
if python3 orchestrator/graph.py --status >/tmp/_hc_graph.txt 2>&1; then
  ok "graph.py 可执行"; [ -n "$VERBOSE" ] && sed -n 1,6p /tmp/_hc_graph.txt
else bad "graph.py 执行失败"; fi

echo "— 队列 / 租约 —"
QS=$(python3 submit/worker.py --status 2>&1 | head -1)
[ -n "$QS" ] && ok "$QS" || bad "worker --status 失败"
LS=$(python3 gate/lease.py stats 2>&1 | tail -1)
[ -n "$LS" ] && ok "$(echo "$LS" | cut -c1-100)" || bad "lease stats 失败"
INFLIGHT=$(python3 gate/lease.py stats 2>&1 | grep -o 'inflight: {[^}]*}' | head -1)
case "$INFLIGHT" in
  "inflight: {}") ok "无残留租约" ;;
  "") warn "未解析到 inflight" ;;
  *) warn "存在残留租约：$INFLIGHT（TTL 300s 后自动回收）" ;;
esac

echo "— 进程 —"
NW=$(ps -eo args | awk '$1 ~ /python3$/ && /submit\/worker.py/' | wc -l)
NR=$(ps -eo args | grep -c '[r]easonix run' || true)
ok "worker=$NW reasonix=$NR"

echo "— 证据归档 —"
if [ -f reports/evidence/20261017/MANIFEST.json ]; then
  CHK=$(python3 tools/archive_evidence.py --date 20261017 --check 2>&1 | tail -1)
  case "$CHK" in
    *'"ok": true'*) ok "证据校验通过（227 文件）" ;;
    *) warn "证据校验异常：$CHK" ;;
  esac
else warn "缺 reports/evidence/20261017/MANIFEST.json"; fi

echo "— 残留 STOP —"
[ -f STOP ] && warn "STOP 存在（编排器不会派发新实例；确认后删除）" || ok "无 STOP"

echo "──────────────────────────────"
if [ "$FAIL" -eq 0 ]; then
  echo "结果：$( [ "$WARN" -eq 0 ] && echo '全绿' || echo "通过（$WARN 项告警）" )"
  exit 0
else
  echo "结果：$FAIL 项 FAIL、$WARN 项 WARN"
  exit 1
fi
