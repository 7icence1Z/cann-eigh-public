#!/usr/bin/env bash
# 让 Claude Code 走记录代理(7791)跑一次，触发上游请求（预期 400）。
# 用法: bash run_cc_probe.sh <cwd>
set -u
CWD="${1:-/home/wzh/go/cannjudge/eigh}"
cd "$CWD" || exit 1

set -a
# shellcheck disable=SC1091
source /home/wzh/go/opencode-keys.env
set +a

export PATH="/home/wzh/go/bin:$PATH"
export CLAUDE_CONFIG_DIR=/home/wzh/.cache/claude-go
export ANTHROPIC_BASE_URL="http://127.0.0.1:7791"
export ANTHROPIC_API_KEY="$OPENCODE_GO_API_KEY"
export ANTHROPIC_MODEL="${PROBE_MODEL:-claude-haiku-5-5}"
export ANTHROPIC_SMALL_FAST_MODEL="$ANTHROPIC_MODEL"
export ANTHROPIC_CUSTOM_HEADERS="x-opencode-session: probe-$(date +%s)"
export NO_PROXY="127.0.0.1,localhost"
export no_proxy="127.0.0.1,localhost"
export CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT=1
export API_TIMEOUT_MS=120000

timeout 150 claude -p "say only: hi" --dangerously-skip-permissions > /home/wzh/go/cannjudge/eigh/.probe/cc.out 2> /home/wzh/go/cannjudge/eigh/.probe/cc.err
echo "CC_EXIT=$?"
echo "--- cc.out (head) ---"; head -c 400 /home/wzh/go/cannjudge/eigh/.probe/cc.out 2>/dev/null; echo
echo "--- cc.err (head) ---"; head -c 600 /home/wzh/go/cannjudge/eigh/.probe/cc.err 2>/dev/null; echo
