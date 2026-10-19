#!/usr/bin/env bash
# launch_wave.sh <wave> [parallel] — 从 WSL 宿主态启动 verimode3 波次（脱离会话进程组）
# 必须在 wsl.exe 跳板里跑：沙箱内 ~/.reasonix-local/.env 被遮蔽。
set -uo pipefail
cd /home/wzh/go/verimode3
set -a
# shellcheck disable=SC1091
source config/verimode3.env
set +a

WAVE="${1:?wave id, e.g. W19}"
PAR="${2:-10}"
LOG="logs/${WAVE}-$(date +%H%M%S).log"

setsid nohup python3 -u orchestrator/graph.py --wave "$WAVE" --parallel "$PAR" \
  > "$LOG" 2>&1 < /dev/null &
PID=$!
sleep 3
echo "launched wave=$WAVE parallel=$PAR log=$LOG launcher_pid=$PID"
pgrep -af "orchestrator/graph.py --wave $WAVE" | head -3
