#!/usr/bin/env bash
# invite.sh — 给 GitHub 用户名发 write 邀请（需要 PAT，classic repo scope）
# 用户名从 ~/go/credentials/gh-collaborators.txt 读（每行一个，忽略 # 注释）
set -euo pipefail
TOK_FILE="${TOK_FILE:-$HOME/go/credentials/gh-pat.txt}"
NAME_FILE="${NAME_FILE:-$HOME/go/credentials/gh-collaborators.txt}"
[ -f "$TOK_FILE" ] || { echo "[error] 缺 token 文件"; exit 2; }
[ -f "$NAME_FILE" ] || { echo "[error] 缺用户名文件：$NAME_FILE"; exit 2; }
TOKEN="$(tr -d ' \r\n' < "$TOK_FILE")"
REPO="U-Illll/cann-eigh"
while IFS= read -r u; do
  u="$(echo "$u" | sed 's/#.*//' | tr -d ' \r')"
  [ -z "$u" ] && continue
  code=$(curl -s -o /tmp/inv.json -w '%{http_code}' -X PUT \
    -H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/collaborators/$u" -d '{"permission":"push"}')
  echo "$u -> HTTP $code $(head -c 160 /tmp/inv.json | tr -d '\n')"
done < "$NAME_FILE"
