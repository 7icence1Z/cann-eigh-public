#!/usr/bin/env bash
# 从探索树看 CANN 进度（替代桌面交接/快照文档）
# 用法：bash ~/go/cann-kb/status.sh [--campaign <path>] [--json]
set -euo pipefail
exec python3 "$(cd "$(dirname "$0")" && pwd)/status.py" "$@"
