#!/usr/bin/env bash
# =============================================================================
# submit_gate.sh — CANNJudge eigh 的【唯一】提交入口（2026-10-17 v2）
# -----------------------------------------------------------------------------
# 为什么要有这个脚本（实读代码后的结论，不是推测）：
#   仓库里存在【两条互不同步】的提交链路：
#     链路 A：work/nightly/submit.py → 生成 cannjudge-bot/_payload.json
#             **实测该文件只有 3 个键**（op_kernel/kernel、op_host、tiling.h），
#             **tiling_key_linalg_eigh.h 根本不在 payload 里** ⇒ 提交的 4 份源码
#             里有 1 份是平台上的上一版残留 ⇒ 版本混合 ⇒ 编译错误 ⇒ latest 计榜被覆盖。
#     链路 B：cannjudge-bot/submit3_direct.js（与 Desktop/CANNJudge-总库 那份 md5 一致）
#             payload = 4 字段，且 tiling_key_h 带 `// TilingKey模板定义的头文件\n` 前缀
#             ⇒ **这是唯一正确的链路**，本脚本只包它。
#   另外旧 cj.sh 的默认工程目录是 ./proto（草稿目录）、且不提取 submissionId。
#
# 本脚本做六件事：
#   1) 解析 --variant，拒绝 proto 草稿
#   2) 合规门禁（compliance_check.py 规则 1+2 必须 0 命中）
#   3) 4×sha256 打印（源目录）并**同步到 cannjudge-bot/src**，再校验目标 sha256
#   4) --dry-run：只跑 `node submit3_direct.js --dry`（取 user_id、算 payload 大小，不提交）
#   5) 真提交：跑 `node submit3_direct.js`，从响应体精确抓 submissionId
#   6) 落 _probe_<sid>.json；抓不到 sid 立刻 abort 并提示查最新提交，绝不重试
#
# 用法：
#   bash tools/submit_gate.sh --variant baseline --dry-run
#   bash tools/submit_gate.sh --variant baseline --yes        # 真提交（覆盖 latest）
#   bash tools/submit_gate.sh --variant baseline --yes --poll # 提交后自动轮询结果
# =============================================================================
set -uo pipefail

EIGH="/home/wzh/go/cannjudge/eigh"
PY="/home/wzh/go/cannjudge/pyvenv/bin/python"
CMD="/mnt/c/Windows/System32/cmd.exe"
BOT_WSL="/mnt/c/Users/汪子恒/cannjudge-bot"
BOT_WIN='C:\Users\汪子恒\cannjudge-bot'
VARIANTS="$EIGH/work/m4-compute-apply-20261016/cannlab-kit/variants"
PROBE_DIR="$EIGH/.cannjudge/probes"
FILES=(op_kernel/linalg_eigh_tiling.h op_kernel/tiling_key_linalg_eigh.h op_host/linalg_eigh.cpp op_kernel/linalg_eigh.cpp)

VARIANT=""; DRY=0; YES=0; POLL=0; CDP_PORT="${CDP_PORT:-9340}"
while (($#)); do
  case "$1" in
    --variant) VARIANT="${2:-}"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    --yes) YES=1; shift ;;
    --poll) POLL=1; shift ;;
    -h|--help) sed -n '1,38p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "[gate] 未知参数: $1" >&2; exit 2 ;;
  esac
done

die() { echo "[gate] 拒绝提交：$*" >&2; exit 78; }
[[ -n "$VARIANT" ]] || die "必须显式 --variant（本脚本无默认值，防手滑）"

case "$VARIANT" in
  baseline|submit) SRC="$EIGH/submit/code" ;;
  proto) die "proto 是草稿目录，禁止提交" ;;
  *) SRC="$VARIANTS/$VARIANT" ;;
esac
[[ -d "$SRC" ]] || die "variant 目录不存在: $SRC"
for f in "${FILES[@]}"; do [[ -f "$SRC/$f" ]] || die "缺文件: $SRC/$f"; done
[[ -d "$BOT_WSL/src" ]] || die "缺 cannjudge-bot/src: $BOT_WSL/src"

echo "=============================================================="
echo " variant : $VARIANT"
echo " source  : $SRC"
echo " bot/src : $BOT_WSL/src"
echo "=============================================================="

# ---- 1) 合规门禁 ------------------------------------------------------------
echo "[gate] 合规门禁 ..."
CMPL="$EIGH/work/nightly/tools/compliance_check.py"
[[ -f "$CMPL" ]] || die "缺合规门禁脚本: $CMPL"
if ! "$PY" "$CMPL" "$SRC" > /tmp/gate_compliance.txt 2>&1; then
  cat /tmp/gate_compliance.txt; die "合规门禁未通过（规则 1/2 有命中）"
fi
grep -E "提交红线|规则[123]" /tmp/gate_compliance.txt | tail -4

# ---- 2) sha256（源） --------------------------------------------------------
echo "[gate] 源目录 sha256："
"$PY" - "$SRC" "${FILES[@]}" <<'PY'
import hashlib, pathlib, sys
src = pathlib.Path(sys.argv[1])
for rel in sys.argv[2:]:
    p = src / rel
    print(f"  {hashlib.sha256(p.read_bytes()).hexdigest()[:16]}…  {p.stat().st_size:>7}B  {rel}")
k = src / "op_host/linalg_eigh.cpp"
for i, line in enumerate(k.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
    if 'needGmWs' in line:
        print(f"  [host:{i}] {line.strip()[:110]}"); break
PY

# ---- 3) 同步到 bot/src 并回校 -------------------------------------------------
echo "[gate] 同步到 bot/src ..."
for f in "${FILES[@]}"; do
  mkdir -p "$BOT_WSL/src/$(dirname "$f")"
  cp -f "$SRC/$f" "$BOT_WSL/src/$f" || die "cp 失败: $f"
done
MISMATCH=0
for f in "${FILES[@]}"; do
  a=$(sha256sum "$SRC/$f" | cut -c1-16); b=$(sha256sum "$BOT_WSL/src/$f" | cut -c1-16)
  [[ "$a" == "$b" ]] || { echo "[gate] ❌ sha256 不符: $f  src=$a bot=$b" >&2; MISMATCH=1; }
done
(( MISMATCH == 0 )) || die "同步后 sha256 不一致（传输被截断？）"
echo "[gate] ✓ 4 文件同步且 sha256 一致"

# ---- 4) 跑 Windows 侧 node --------------------------------------------------
run_bot() {   # $1 = extra args ; 回显日志路径
  # 2026-10-20 W24：改走 CDP 常驻浏览器（与 lstsq 一致）。
  # 原因：Playwright launchPersistentContext 在本机 Chrome 154 上读不到登录 cookie，
  #       submit3_direct.js 在默认 profile 上恒 NOT_LOGGED_IN；cdp_submit_eigh.js 复用
  #       用户已登录的常驻 Chrome（profile-own-full-20261020），页面上下文 fetch 提交。
  local log="/tmp/gate_bot_$(date +%s%N).log"
  "$CMD" /c "chcp 65001 >nul && cd /d $BOT_WIN && set CDP_PORT=${CDP_PORT:-9340} && node cdp_submit_eigh.js $1" > "$log" 2>&1
  echo "$log"
}

if (( DRY )); then
  LOG=$(run_bot "--dry")
  echo "[gate] --- submit3_direct.js --dry ---"; cat "$LOG"
  grep -q '\[DRY\]' "$LOG" || die "dry 运行未产出 [DRY] 标记（见 $LOG）"
  echo "[gate] --dry-run 完成：未提交。"
  exit 0
fi

(( YES )) || die "真提交必须加 --yes（latest 计榜，会覆盖线上成绩）"

# ---- 5) 真提交 --------------------------------------------------------------
LOG=$(run_bot "")
echo "[gate] --- submit3_direct.js ---"; cat "$LOG"
mkdir -p "$PROBE_DIR"

SID=$(grep -oE '"submissionId"\s*:\s*"[0-9a-f]{24}"' "$LOG" | head -1 | grep -oE '[0-9a-f]{24}' || true)
if [[ -z "$SID" ]]; then
  echo "[gate] ❌ 未抓到 submissionId —— 不要重复提交！先查最新：" >&2
  echo "        bash tools/cj.sh latest   （或页面 /public/2026_electronic/eigh/submit）" >&2
  exit 79
fi

TS="$(date '+%Y-%m-%dT%H:%M:%S')"
cat > "$PROBE_DIR/_probe_$SID.json" <<JSON
{"submission_id":"$SID","variant":"$VARIANT","ts":"$TS","source":"$SRC","log":"$LOG"}
JSON
echo "[gate] ✅ submissionId=$SID"
echo "[gate] 探针: $PROBE_DIR/_probe_$SID.json"

if (( POLL )); then
  echo "[gate] 轮询结果 ..."
  "$CMD" /c "cd /d $BOT_WIN && node poll_sub.js $SID 900" 2>&1 | tail -30
fi
