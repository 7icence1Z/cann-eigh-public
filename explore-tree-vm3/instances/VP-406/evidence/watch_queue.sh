#!/usr/bin/env bash
# VP-406：轮询队列，等 worker 把 id=174 提交并给出 sid / 终态。
# 只读 submit/worker.py --status（不提交、不改队列）。
set -u
cd /home/wzh/go/verimode3 || exit 1
for i in $(seq 1 240); do
  line=$(python3 submit/worker.py --status 2>/dev/null | grep "VP-406")
  echo "$(date +%H:%M:%S) $line"
  case "$line" in
    *JUDGING*|*DONE*|*FAILED*) echo "TERMINAL: $line"; exit 0 ;;
  esac
  sleep 60
done
echo "TIMEOUT after 240 min"
