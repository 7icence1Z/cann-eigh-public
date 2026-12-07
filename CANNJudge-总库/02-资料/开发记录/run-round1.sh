#!/bin/bash
# run-round1.sh —— 探索树第一轮多模型讨论派发器（2026-10-11）
# 输入: brief-01.md   输出: round1/<model>.md + round1/<model>.err
set -u
cd /home/wzh/go/cannjudge/eigh/discussion
mkdir -p round1
BRIEF="$PWD/brief-01.md"
GOCHAT=/home/wzh/go/reasonix-scripts/gochat.sh

run_gochat() {
  local model="$1"
  echo "[$(date '+%H:%M:%S')] START $model"
  GOCHAT_MAX_TOKENS=4000 GOCHAT_TIMEOUT=1500 bash "$GOCHAT" "$model" "@$BRIEF" "disc-r1-${model}" \
    > "round1/${model}.md" 2> "round1/${model}.err"
  local rc=$?
  echo "[$(date '+%H:%M:%S')] DONE $model rc=$rc size=$(wc -c < "round1/${model}.md" 2>/dev/null)"
}

run_chatanywhere() {
  local model="$1"
  echo "[$(date '+%H:%M:%S')] START $model (chatanywhere)"
  python3 - "$model" "$BRIEF" "/tmp/ca_p_r1.json" <<'PYEOF'
import json, sys
model, bf, outp = sys.argv[1], sys.argv[2], sys.argv[3]
content = open(bf, encoding='utf-8').read()
json.dump({"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 6000},
          open(outp, 'w', encoding='utf-8'))
PYEOF
  curl -s --max-time 1800 "http://127.0.0.1:8080/v1/chat/completions" \
    -H "content-type: application/json" -d @"/tmp/ca_p_r1.json" -o "/tmp/ca_r_r1.json"
  python3 - "$model" "/tmp/ca_r_r1.json" > "round1/${model}.md" <<'PYEOF'
import json, sys
model, rf = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(rf))
    print(d['choices'][0]['message']['content'])
except Exception as e:
    try:
        print("[ERROR]", e, open(rf, encoding='utf-8').read()[:400])
    except Exception:
        print("[ERROR]", e)
PYEOF
  echo "[$(date '+%H:%M:%S')] DONE $model size=$(wc -c < "round1/${model}.md" 2>/dev/null)"
}

# ---- 批 A：直连组（并发 3）----
( run_gochat glm-5.3-flash ) &
( run_gochat deepseek-v4.1-flash ) &
( run_gochat claude-haiku-5-5 ) &
wait
# ---- 批 B：ISP 组（串行，错开通道）----
run_gochat minimax-m3
run_gochat gpt-6-luna
run_gochat grok-4.7
# ---- 批 C：chatanywhere 加强档替代（串行）----
run_chatanywhere gpt-5.6-sol
run_chatanywhere claude-sonnet-5-5
echo "[$(date '+%H:%M:%S')] ALL ROUND1 DONE"
