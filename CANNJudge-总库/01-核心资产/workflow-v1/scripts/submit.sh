#!/bin/bash
# submit.sh — 一键提交（gen-payload → 快照 → Windows submit2.js）
#
# 用法:
#   bash submit.sh --dry            # 干跑（只注入不提交，验证注入链）
#   bash submit.sh --tag v9         # 正式提交 + payload 快照
#   bash submit.sh --tag v9 --dry   # 组合
#
# 前置纪律（工作流红线）: 提交前本地全绿（check_build.sh + twin）
set -u
WF=/home/wzh/go/cannjudge/workflow-v1
BOT_WSL=/mnt/c/Users/汪子恒/cannjudge-bot
BOT_WIN='C:\Users\汪子恒\cannjudge-bot'

DRY=""; TAG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry) DRY="--dry"; shift;;
    --tag) TAG="$2"; shift 2;;
    -h|--help) grep '^#' "$0" | head -12; exit 0;;
    *) echo "未知参数: $1"; exit 2;;
  esac
done

echo "== [1/3] 生成 payload（校验 bot/src 3 文件）=="
python3 "$WF/scripts/gen-payload.py" || exit 1

echo "== [2/3] 快照 _payload.json =="
mkdir -p "$WF/records"
SNAP="$WF/records/payload-$(date +%m%d-%H%M)${TAG:+-$TAG}.json"
cp "$BOT_WSL/_payload.json" "$SNAP"
echo "  快照: $SNAP"

echo "== [3/3] Windows 侧执行 submit2.js${DRY:+（dry-run，不点提交）}=="
/mnt/c/Windows/System32/cmd.exe /c "cd /d ${BOT_WIN} && node submit2.js ${DRY}" 2>&1 | tr -d '\r'
echo ""
echo "完成。拉结果: bash $WF/scripts/pull-results.sh 2"
