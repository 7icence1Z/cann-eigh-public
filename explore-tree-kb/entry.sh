#!/usr/bin/env bash
# CANN 探索树入口协议（蓝图 §6）
# 用法：bash ~/go/cann-kb/entry.sh "n=200 为什么超时" [--campaign eigh]
set -euo pipefail
KB_DIR="$(cd "$(dirname "$0")" && pwd)"
if [ $# -eq 0 ]; then
  echo '用法: bash ~/go/cann-kb/entry.sh "<问题>" [--campaign eigh|lstsq|shared|platform]'
  exit 2
fi
exec python3 "$KB_DIR/cann_search.py" "$@" --budget 2400
