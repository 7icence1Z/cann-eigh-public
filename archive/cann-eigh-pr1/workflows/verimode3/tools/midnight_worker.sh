#!/bin/bash
# midnight_worker.sh — 等平台额度重置（北京时间 00:00）后自动启动提交 worker
# 2026-10-18 夜：平台明确 used=50/remaining=0，reset_at=2026-10-19T00:00:00+08:00
set -u
TARGET=$(date -d "2026-10-19 00:00:40" +%s)
NOW=$(date +%s)
WAIT=$((TARGET - NOW))
echo "[midnight] now=$(date '+%F %T') wait=${WAIT}s"
if [ "$WAIT" -gt 0 ]; then sleep "$WAIT"; fi
cd /home/wzh/go/verimode3 || exit 1
# 僵尸回收：把卡在 SUBMITTING 的条目放回 PENDING
python3 - <<'PY'
import sqlite3
c = sqlite3.connect('/home/wzh/go/verimode3/state/queue.db')
n = c.execute("UPDATE submissions SET status='PENDING' WHERE status='SUBMITTING'").rowcount
c.commit(); c.close()
print('[midnight] requeued SUBMITTING =', n)
PY
VM3_SUBMIT_INTERVAL=210 setsid nohup python3 -u submit/worker.py --loop --sink platform \
  > "logs/w14-worker-$(date +%H%M%S).log" 2>&1 &
sleep 3
echo "[midnight] worker started at $(date '+%F %T')"
