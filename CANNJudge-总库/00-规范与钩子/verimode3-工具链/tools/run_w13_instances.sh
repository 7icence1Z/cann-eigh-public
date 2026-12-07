#!/bin/bash
set -u
cd /home/wzh/go/verimode3 || exit 1
set -a; . config/verimode3.env 2>/dev/null; set +a
LOG="logs/W13-$(date +%H%M%S).log"
setsid nohup python3 -u orchestrator/graph.py --wave W13 --parallel 10 --batches 1 > "$LOG" 2>&1 &
sleep 5
echo "log=$LOG"
tail -5 "$LOG"
