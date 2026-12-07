#!/usr/bin/env bash
# W15 上机流水线 · 阶段 3：取回并落档
# 用法：bash collect.sh <tag> <result.tar.gz 路径>
set -euo pipefail
TAG="${1:?tag}"; SRC="${2:?result.tar.gz}"
LSTSQ=/home/wzh/go/cannjudge/lstsq
DEST="$LSTSQ/w15/runs/$TAG"
mkdir -p "$DEST"
tar xzf "$SRC" -C "$DEST"
echo "[collect] -> $DEST"
echo "--- build.summary ---"; cat "$DEST/logs/build.summary" 2>/dev/null || echo "(missing)"
echo "--- harness.summary ---"; cat "$DEST/logs/harness.summary" 2>/dev/null || echo "(missing)"
python3 "$LSTSQ/w15/pipeline/judge.py" "$DEST"
