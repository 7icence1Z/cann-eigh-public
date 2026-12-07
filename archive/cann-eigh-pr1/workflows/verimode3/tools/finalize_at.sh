#!/bin/bash
# finalize_at.sh — 等到指定时刻后跑 finalize_w13.py
set -u
WHEN="${1:-2026-10-19 01:10:00}"
TARGET=$(date -d "$WHEN" +%s)
NOW=$(date +%s)
WAIT=$((TARGET - NOW))
echo "[finalize] now=$(date '+%F %T') target=$WHEN wait=${WAIT}s"
if [ "$WAIT" -gt 0 ]; then sleep "$WAIT"; fi
cd /home/wzh/go/verimode3 || exit 1
python3 -u tools/finalize_w13.py >> logs/finalize-w13.log 2>&1
echo "[finalize] done at $(date '+%F %T')"
