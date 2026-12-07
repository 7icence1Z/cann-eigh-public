#!/bin/bash
# dispatch.sh — 多模型派发器（讨论/批评）
#
# 用法:
#   bash dispatch.sh <brief.md> <outdir> <model...>            # gochat（opencode go 池）
#   bash dispatch.sh --cachat <brief.md> <outdir> <model...>   # chatanywhere（免费点数有限，勿超发）
#
# 并发模型: 前 --jobs 个（默认 3）后台并发，其余串行（照 eigh 实战批 A/B 模式，防限流）。
# 产出: <outdir>/<model>.md（正文）+ <model>.err（usage/错误）。
# 环境: DISPATCH_MAX_TOKENS（默认 4000）/ DISPATCH_TIMEOUT（默认 1800s）。
set -u
G=/home/wzh/go/reasonix-scripts/gochat.sh
C=/home/wzh/go/reasonix-scripts/cachat.sh

USE_CACHAT=0
JOBS=3
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cachat) USE_CACHAT=1; shift;;
    --jobs) JOBS="$2"; shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done

BRIEF=${ARGS[0]:?'用法: dispatch.sh [--cachat] <brief.md> <outdir> <model...>'}
OUTDIR=${ARGS[1]:?'缺 outdir'}
MODELS=("${ARGS[@]:2}")
[[ ${#MODELS[@]} -gt 0 ]] || { echo "缺模型列表"; exit 2; }
[[ -f "$BRIEF" ]] || { echo "brief 不存在: $BRIEF"; exit 2; }
mkdir -p "$OUTDIR"

run_one() {
  local m="$1"
  echo "[$(date '+%H:%M:%S')] START $m"
  if [[ $USE_CACHAT -eq 1 ]]; then
    CACHAT_MAX_TOKENS=${DISPATCH_MAX_TOKENS:-5000} CACHAT_TIMEOUT=${DISPATCH_TIMEOUT:-1800} \
      bash "$C" "$m" "@$BRIEF" "dispatch-${m}" > "$OUTDIR/${m}.md" 2> "$OUTDIR/${m}.err"
  else
    GOCHAT_MAX_TOKENS=${DISPATCH_MAX_TOKENS:-4000} GOCHAT_TIMEOUT=${DISPATCH_TIMEOUT:-1800} \
      bash "$G" "$m" "@$BRIEF" "dispatch-${m}" > "$OUTDIR/${m}.md" 2> "$OUTDIR/${m}.err"
  fi
  echo "[$(date '+%H:%M:%S')] DONE $m rc=$? size=$(wc -c < "$OUTDIR/${m}.md" 2>/dev/null)"
}

i=0
for m in "${MODELS[@]}"; do
  if (( i < JOBS )); then
    run_one "$m" &
  else
    run_one "$m"
  fi
  ((i++))
done
wait
echo "[$(date '+%H:%M:%S')] ALL DONE -> $OUTDIR"
