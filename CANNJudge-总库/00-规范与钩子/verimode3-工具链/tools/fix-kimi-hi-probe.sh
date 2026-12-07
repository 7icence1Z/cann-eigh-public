#!/usr/bin/env bash
# fix-kimi-hi-probe.sh —— 止血：把 8080/health 探针换成 8080/docs
#
# ## 根因（2026-10-17 实查，证据链闭合）
#   tray-agent-watchdog 每 60s 调 `http://127.0.0.1:8080/health`
#   → 8080 是 free_api（astro3-test/materials/free_api，PID 92630）
#   → `app/api/routes.py:299 GET /health` 对每个平台抽查一个账号
#   → `app/providers/kimi.py:321 authenticate()` 用 `content="hi"` 发网页版消息
#   → **每 60s 在 Kimi 网页版新建一个 "hi" 会话**
#
# ## 修法
#   `/health` → `/v1/models`（实测 200、无需 key、不触发任何 provider 探测）
#   注：/docs 与 /openapi.json 在本服务上实测 404，不可用；/v1/models 是唯一干净端点。
#   只改"自动化周期"探针（watchdog / supervisor）；启动脚本与手动命令的提示行不动。
#
# ## 用法
#   bash tools/fix-kimi-hi-probe.sh                 # dry-run
#   bash tools/fix-kimi-hi-probe.sh --apply         # 真改（逐文件备份）
#   bash tools/fix-kimi-hi-probe.sh --scope=all     # 连启动脚本/手动命令一起改
set -uo pipefail

RS="/home/wzh/go/reasonix-scripts"
APPLY=0
SCOPE="auto"
for a in "$@"; do
  case "$a" in
    --apply) APPLY=1 ;;
    --scope=*) SCOPE="${a#--scope=}" ;;
    -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
    *) echo "未知参数 $a" >&2; exit 2 ;;
  esac
done

# auto = 只改周期探针；all = 全部
if [ "$SCOPE" = "auto" ]; then
  FILES=(
    "$RS/tri-agent-watchdog.sh"
    "$RS/tri-agent-supervisor.sh"
  )
else
  FILES=(
    "$RS/tri-agent-watchdog.sh"
    "$RS/tri-agent-supervisor.sh"
    "$RS/start-gateway-freeapi.sh"
    "$RS/agent-start-all.sh"
    "/home/wzh/go/agent-start/scripts/health_check.sh"
    "/home/wzh/go/agent-start/scripts/start_all.sh"
  )
fi

TS=$(date +%Y%m%d-%H%M%S)
total=0
for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "[skip] 不存在 $f"; continue; }
  n=$(grep -c '8080/health' "$f" 2>/dev/null || true)
  [ "$n" -eq 0 ] && { echo "[ok]   $f（无需改）"; continue; }
  echo "[hit]  $f → $n 处"
  grep -n '8080/health' "$f" | sed 's/^/        /'
  total=$((total + n))
  if [ "$APPLY" -eq 1 ]; then
    cp -p "$f" "$f.bak-$TS"
    # 注意：分隔符用 #，因为模式里含 |（不能再用 | 当分隔符，会截断 s 命令）
    sed -i -E 's#(127\.0\.0\.1|localhost):8080/health#\1:8080/v1/models#g' "$f"
    left=$(grep -c '8080/health' "$f" 2>/dev/null || true)
    echo "        -> 已改，残留 $left；备份 $f.bak-$TS"
  fi
done

echo
echo "合计命中 $total 处"
if [ "$APPLY" -ne 1 ]; then
  echo "[dry-run] 未写入。执行：bash $0 --apply"
else
  echo "[done] 生效：watchdog/supervisor 下一轮（≤60s）自动用新探针，无需重启"
  echo "       验证：grep -rn '8080/v1/models' $RS/tri-agent-watchdog.sh"
  echo "       回滚：for b in $RS/*.bak-$TS; do mv \"\$b\" \"\${b%.bak-$TS}\"; done"
fi
