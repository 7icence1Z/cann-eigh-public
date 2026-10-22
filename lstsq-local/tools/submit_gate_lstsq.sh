#!/usr/bin/env bash
# =============================================================================
# submit_gate_lstsq.sh — CANNJudge lstsq 的【唯一】提交入口（2026-10-17 v1）
# -----------------------------------------------------------------------------
# 由 eigh/tools/submit_gate.sh 改造而来，只改 4 处（根目录 / 4 文件列表 /
# 源目录解析 / problem 归属脚本 submit_lstsq.js + src_lstsq），保留原脚本的
# 六件事（这是它值钱的地方）：
#   1) 解析 --variant，拒绝 proto 草稿目录
#   2) 合规门禁（tools/compliance_check.py 规则 1+2 必须 0 命中）
#   3) 4×sha256 打印（源目录）并同步到 cannjudge-bot/src_lstsq，再回校 sha256
#   4) --dry-run：只跑 `node submit_lstsq.js --dry`（取 user_id、算 payload 大小）
#   5) 真提交：跑 `node submit_lstsq.js`，从响应体精确抓 submissionId
#   6) 落 probe/_probe_<sid>.json；抓不到 sid 立刻 abort 并提示查最新，绝不重试
#
# 用法：
#   bash tools/submit_gate_lstsq.sh --variant probe --dry-run
#   bash tools/submit_gate_lstsq.sh --variant probe --yes
#   bash tools/submit_gate_lstsq.sh --variant probe --yes --poll
# =============================================================================
set -uo pipefail

LTSQ="/home/wzh/go/cannjudge/lstsq"
PY="/home/wzh/go/cannjudge/pyvenv/bin/python"
CMD="/mnt/c/Windows/System32/cmd.exe"
BOT_WSL="/mnt/c/Users/汪子恒/cannjudge-bot"
BOT_WIN='C:\Users\汪子恒\cannjudge-bot'
VARIANTS="$LTSQ/work"
PROBE_DIR="$LTSQ/probe"
FILES=(op_kernel/linalg_lstsq_tiling.h op_kernel/tiling_key_linalg_lstsq.h op_host/linalg_lstsq.cpp op_kernel/linalg_lstsq.cpp)
PROBLEM_ID="6ab0ff69b0477ec41e3515bc"
BOT_SRC="src_lstsq"

VARIANT=""; DRY=0; YES=0; POLL=0; CDP_PORT="9340"
while (($#)); do
  case "$1" in
    --variant) VARIANT="${2:-}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --yes) YES=1; shift ;;
    --poll) POLL=1; shift ;;
    --cdp-port) CDP_PORT="${2:-9340}"; shift 2 ;;
    -h|--help) sed -n '1,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[gate] 未知参数: $1" >&2; exit 2 ;;
  esac
done

die() { echo "[gate] 拒绝提交：$*" >&2; exit 78; }
[[ -n "$VARIANT" ]] || die "必须显式 --variant（本脚本无默认值，防手滑）"

case "$VARIANT" in
  probe|baseline|submit) SRC="$LTSQ/submit/code" ;;
  proto) die "proto 是草稿目录，禁止提交" ;;
  *) SRC="$VARIANTS/$VARIANT/code" ;;
esac
[[ -d "$SRC" ]] || die "variant 目录不存在: $SRC"
for f in "${FILES[@]}"; do [[ -f "$SRC/$f" ]] || die "缺文件: $SRC/$f"; done
[[ -d "$BOT_WSL/$BOT_SRC" ]] || die "缺 cannjudge-bot/$BOT_SRC: $BOT_WSL/$BOT_SRC"

echo "=============================================================="
echo " problem : $PROBLEM_ID"
echo " variant : $VARIANT"
echo " source  : $SRC"
echo " bot/src : $BOT_WSL/$BOT_SRC"
echo "=============================================================="

# ---- 1) 合规门禁 ------------------------------------------------------------
echo "[gate] 合规门禁 ..."
CMPL="$LTSQ/tools/compliance_check.py"
[[ -f "$CMPL" ]] || die "缺合规门禁脚本: $CMPL"
if ! "$PY" "$CMPL" "$SRC" > /tmp/gate_compliance.txt 2>&1; then
  cat /tmp/gate_compliance.txt; die "合规门禁未通过（规则 1/2 有命中）"
fi
grep -E "提交红线|规则[123]" /tmp/gate_compliance.txt | tail -4

# ---- 2) sha256（源）+ 关键行诊断 --------------------------------------------
echo "[gate] 源目录 sha256："
"$PY" - "$SRC" "${FILES[@]}" <<'PY'
import hashlib, pathlib, sys
src = pathlib.Path(sys.argv[1])
for rel in sys.argv[2:]:
    p = src / rel
    print(f"  {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}…  {p.stat().st_size:>7}B  {rel}")
h = src / "op_host/linalg_lstsq.cpp"
for i, line in enumerate(h.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
    if 'SetBlockDim' in line or 'currentWorkspace[0]' in line:
        print(f"  [host:{i}] {line.strip()[:110]}")
PY
echo "[gate] 源目录内容 md5 合计（回滚点）：$(find "$SRC" -name '*.cpp' -o -name '*.h' | sort | xargs cat | md5sum | cut -c1-16)"

# ---- 3) 同步到 bot/src_lstsq 并回校 -----------------------------------------
echo "[gate] 同步到 bot/$BOT_SRC ..."
for f in "${FILES[@]}"; do
  mkdir -p "$BOT_WSL/$BOT_SRC/$(dirname "$f")"
  cp -f "$SRC/$f" "$BOT_WSL/$BOT_SRC/$f" || die "cp 失败: $f"
done
MISMATCH=0
for f in "${FILES[@]}"; do
  a=$(sha256sum "$SRC/$f" | cut -c1-16); b=$(sha256sum "$BOT_WSL/$BOT_SRC/$f" | cut -c1-16)
  [[ "$a" == "$b" ]] || { echo "[gate] ❌ sha256 不符: $f  src=$a bot=$b" >&2; MISMATCH=1; }
done
(( MISMATCH == 0 )) || die "同步后 sha256 不一致（传输被截断？）"
echo "[gate] ✓ 4 文件同步且 sha256 一致"

# ---- 4) 跑 Windows 侧 node --------------------------------------------------
# 走 CDP 常驻浏览器（2026-10-17 实测：Playwright 独立启动读不到 cannjudge 登录 cookie，
# ctx.cookies() 返回空且 session cookie 不落盘 ⇒ 必须复用用户手工登录过的浏览器实例）。
# 前置：一个带 --remote-debugging-port=$CDP_PORT 的 Chrome 常驻在 bot profile 上。
run_bot() {   # $1 = extra args ; 回显日志路径
  local log="/tmp/gate_bot_$(date +%s%N).log"
  "$CMD" /c "chcp 65001 >nul && cd /d $BOT_WIN && set CDP_PORT=$CDP_PORT && node cdp_submit.js $1" > "$log" 2>&1
  echo "$log"
}

if (( DRY )); then
  LOG=$(run_bot "--dry")
  echo "[gate] --- cdp_submit.js --dry (CDP :$CDP_PORT) ---"; cat "$LOG"
  grep -q '\[DRY\]' "$LOG" || die "dry 运行未产出 [DRY] 标记（见 $LOG）"
  echo "[gate] --dry-run 完成：未提交。"
  exit 0
fi

(( YES )) || die "真提交必须加 --yes（latest 计榜，会覆盖线上成绩）"

# ---- 5) 真提交 --------------------------------------------------------------
LOG=$(run_bot "")
echo "[gate] --- cdp_submit.js (CDP :$CDP_PORT) ---"; cat "$LOG"
mkdir -p "$PROBE_DIR"

SID=$(grep -oE '"submissionId"\s*:\s*"[0-9a-f]{24}"' "$LOG" | head -1 | grep -oE '[0-9a-f]{24}' || true)
if [[ -z "$SID" ]]; then
  SID=$(grep -oE '"ID"\s*:\s*"[0-9a-f]{24}"' "$LOG" | head -1 | grep -oE '[0-9a-f]{24}' || true)
fi
if [[ -z "$SID" ]]; then
  echo "[gate] ❌ 未抓到 submissionId —— 不要重复提交！先查最新：" >&2
  echo "        页面 https://cannjudge.cn/public/2026_electronic/lstsq/submit 的提交历史" >&2
  exit 79
fi

TS="$(date '+%Y-%m-%dT%H:%M:%S')"
cat > "$PROBE_DIR/_probe_$SID.json" <<JSON
{"submission_id":"$SID","variant":"$VARIANT","ts":"$TS","source":"$SRC","problem_id":"$PROBLEM_ID","log":"$LOG"}
JSON
echo "[gate] ✅ submissionId=$SID"
echo "[gate] 探针: $PROBE_DIR/_probe_$SID.json"

if (( POLL )); then
  echo "[gate] 轮询结果 ..."
  "$CMD" /c "cd /d $BOT_WIN && node poll_sub.js $SID 900" 2>&1 | tail -30
fi
