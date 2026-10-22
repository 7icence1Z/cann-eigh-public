#!/bin/bash
# run-critique1.sh —— 批评者池第一轮派发（2026-10-11）
# 输入: critique-01.md   输出: critique1/<model>.md
# 注意: luna/grok 跳过（ISP 通道限流恢复中）；网页版挂起中
set -u
cd /home/wzh/go/cannjudge/eigh/discussion
mkdir -p critique1
BRIEF="$PWD/critique-01.md"
G=/home/wzh/go/reasonix-scripts/gochat.sh
C=/home/wzh/go/reasonix-scripts/cachat.sh

rung() {
  local m="$1"
  echo "[$(date '+%H:%M:%S')] START $m"
  GOCHAT_MAX_TOKENS=5000 GOCHAT_TIMEOUT=600 bash "$G" "$m" "@$BRIEF" "crit1-${m}" > "critique1/${m}.md" 2> "critique1/${m}.err"
  echo "[$(date '+%H:%M:%S')] DONE $m rc=$? size=$(wc -c < "critique1/${m}.md")"
}
runc() {
  local m="$1"
  echo "[$(date '+%H:%M:%S')] START $m (cachat)"
  CACHAT_MAX_TOKENS=5000 CACHAT_TIMEOUT=600 bash "$C" "$m" "@$BRIEF" "crit1-${m}" > "critique1/${m}.md" 2> "critique1/${m}.err"
  echo "[$(date '+%H:%M:%S')] DONE $m rc=$? size=$(wc -c < "critique1/${m}.md")"
}

( rung glm-5.3-flash ) &
( rung deepseek-v4.1-flash ) &
( rung claude-haiku-5-5 ) &
wait
rung kimi-k3
rung minimax-m3
runc gpt-5.6-sol
runc claude-sonnet-5-5
echo "[$(date '+%H:%M:%S')] CRITIQUE1 ALL DONE"
