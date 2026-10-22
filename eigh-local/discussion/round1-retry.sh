#!/bin/bash
# round1-retry.sh —— 补齐第一轮讨论失败的模型（2026-10-11）
set -u
cd /home/wzh/go/cannjudge/eigh/discussion
BRIEF="$PWD/brief-01.md"
GOCHAT=/home/wzh/go/reasonix-scripts/gochat.sh
CACHAT=/home/wzh/go/reasonix-scripts/cachat.sh

echo "[$(date '+%H:%M:%S')] === 重跑 go 池失败模型（并发 2）==="
( GOCHAT_MAX_TOKENS=16000 GOCHAT_TIMEOUT=1800 bash "$GOCHAT" claude-haiku-5-5 "@$BRIEF" "disc-r1-haiku-v2" \
    > round1/claude-haiku-5-5.md 2> round1/claude-haiku-5-5.err; \
  echo "[$(date '+%H:%M:%S')] haiku rc=$? size=$(wc -c < round1/claude-haiku-5-5.md)" ) &
( GOCHAT_MAX_TOKENS=16000 GOCHAT_TIMEOUT=1800 bash "$GOCHAT" deepseek-v4.1-flash "@$BRIEF" "disc-r1-dsv41-v2" \
    > round1/deepseek-v4.1-flash.md 2> round1/deepseek-v4.1-flash.err; \
  echo "[$(date '+%H:%M:%S')] dsv41 rc=$? size=$(wc -c < round1/deepseek-v4.1-flash.md)" ) &
wait
echo "[$(date '+%H:%M:%S')] === grok（responses 路由修复后）==="
GOCHAT_MAX_TOKENS=8000 GOCHAT_TIMEOUT=1800 bash "$GOCHAT" grok-4.7 "@$BRIEF" "disc-r1-grok-v2" \
  > round1/grok-4.7.md 2> round1/grok-4.7.err
echo "[$(date '+%H:%M:%S')] grok rc=$? size=$(wc -c < round1/grok-4.7.md)"
echo "[$(date '+%H:%M:%S')] === kimi-k3（Sonnet 位替补）==="
GOCHAT_MAX_TOKENS=8000 GOCHAT_TIMEOUT=1800 bash "$GOCHAT" kimi-k3 "@$BRIEF" "disc-r1-kimi" \
  > round1/kimi-k3.md 2> round1/kimi-k3.err
echo "[$(date '+%H:%M:%S')] kimi rc=$? size=$(wc -c < round1/kimi-k3.md)"
echo "[$(date '+%H:%M:%S')] === chatanywhere 加强档（串行）==="
CACHAT_MAX_TOKENS=8000 CACHAT_TIMEOUT=1800 bash "$CACHAT" gpt-5.6-sol "@$BRIEF" "disc-r1-sol" \
  > round1/gpt-5.6-sol.md 2> round1/gpt-5.6-sol.err
echo "[$(date '+%H:%M:%S')] sol rc=$? size=$(wc -c < round1/gpt-5.6-sol.md)"
CACHAT_MAX_TOKENS=8000 CACHAT_TIMEOUT=1800 bash "$CACHAT" gpt-6-astra "@$BRIEF" "disc-r1-astra" \
  > round1/gpt-6-astra.md 2> round1/gpt-6-astra.err
echo "[$(date '+%H:%M:%S')] astra rc=$? size=$(wc -c < round1/gpt-6-astra.md)"
echo "[$(date '+%H:%M:%S')] === RETRY ALL DONE ==="
