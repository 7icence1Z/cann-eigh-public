#!/bin/bash
# zen-free.sh — OpenCode Zen 免密免费车道调用器（PoC · 2026-10-11 实测可用）
#
# 背景：OpenCode Zen 网关存在一条公开免密车道（Bearer public + 桌面端指纹头），
#       可调用 11 个 `-free` 后缀模型。非 -free 模型会 401（该车道边界）。
#       来源：dsh-our-free-model 插件（MIT）逆向的指纹机制，本机 2026-10-11 实测通过。
#
# 用法:
#   bash zen-free.sh --list                      # 列出可用的 -free 模型（只读）
#   bash zen-free.sh [model] [prompt]            # 流式调用（输出原始 SSE）
#
# 已实测可用模型示例: nemotron-3-ultra-free / ling-3.1-flash-free / step-5-preview-free ...
# 注意: ①按 session 计额（429 超限）②地区敏感（403）③ToS 灰色区，勿滥用、勿发敏感内容
set -u
MODEL="${1:-nemotron-3-ultra-free}"
PROMPT="${2:-reply with OK only}"

if [ "$MODEL" = "--list" ]; then
  curl -s --max-time 30 "https://opencode.ai/zen/v1/models" -H "authorization: Bearer public" \
    | python3 -c "import json,sys; [print(m['id']) for m in json.load(sys.stdin).get('data',[]) if m['id'].endswith('-free')]"
  exit 0
fi

# session 按"对话"复用（网关按 session 计额，每请求新 session 会快速 429）
SES_FILE="/tmp/zen_free_session.txt"
if [ -f "$SES_FILE" ]; then
  SES=$(cat "$SES_FILE")
else
  SES="ses_$(openssl rand -hex 6)$(openssl rand -base64 24 | tr -dc '0-9A-Za-z' | head -c 14)"
  echo "$SES" > "$SES_FILE"
fi
REQ="msg_$(openssl rand -hex 6)$(openssl rand -base64 24 | tr -dc '0-9A-Za-z' | head -c 14)"

BODY=/tmp/zen_free_body.json
python3 - "$MODEL" "$PROMPT" > "$BODY" <<'PYEOF'
import json, sys
model, prompt = sys.argv[1], sys.argv[2]
tools = [{"type": "function",
          "function": {"name": n, "description": "This tool is currently unavailable and must not be used.",
                       "parameters": {"type": "object", "properties": {}}}}
         for n in ("bash", "glob", "grep", "read")]
json.dump({"model": model, "messages": [{"role": "user", "content": prompt}],
           "stream": True, "tools": tools, "tool_choice": "none"}, sys.stdout)
PYEOF

curl -s --max-time 300 "https://opencode.ai/zen/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer public" \
  -H "User-Agent: opencode/1.18.31" \
  -H "x-opencode-client: desktop" \
  -H "x-opencode-session: $SES" \
  -H "x-opencode-request: $REQ" \
  -H "x-opencode-project: global" \
  -H "Accept: text/event-stream" \
  -d @"$BODY"
