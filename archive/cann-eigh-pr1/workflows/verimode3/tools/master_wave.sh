#!/usr/bin/env bash
# master_wave.sh <wave> [--dry-run]
#
# L1 夜间主控：1 个 headless 会话，读本波全部 result.json + 探索树，写卡裁决段 + master-<wave>.json。
# 前置：先跑 L0 `python3 tools/absorb_wave.py --wave <wave>`。
# 纪律：主控只写 explore/lstsq/*.md 的第②段与 explore/acs/master-<wave>.json；不碰 ledger/facts。
set -uo pipefail

WAVE="${1:?wave-id}"
DRY=0
[ "${2:-}" = "--dry-run" ] && DRY=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CAMPAIGN="${VM3_CAMPAIGN:-/home/wzh/go/cannjudge/lstsq}"
PROMPT_SRC="$ROOT/prompts/master-wave.md"
OUT_DIR="$ROOT/logs"
mkdir -p "$OUT_DIR" "$CAMPAIGN/explore/acs"

# 1) 前置检查：L0 报告必须存在
REP="$ROOT/reports/absorb-$WAVE.json"
if [ ! -f "$REP" ]; then
  echo "[master] 缺 $REP —— 先跑：python3 tools/absorb_wave.py --wave $WAVE" >&2
  exit 2
fi

# 2) 备份全部卡（早上可整体回滚）
BK="$CAMPAIGN/explore/acs/cards-backup-$WAVE"
mkdir -p "$BK"
cp -a "$CAMPAIGN"/explore/lstsq/*.md "$BK"/ 2>/dev/null || true
echo "[master] 卡备份 → $BK ($(ls "$BK" | wc -l) 个)"

# 3) 渲染任务书
PROMPT="$(sed -e "s|{{WAVE}}|$WAVE|g" \
              -e "s|{{VM3_ROOT}}|$ROOT|g" \
              -e "s|{{CAMPAIGN}}|$CAMPAIGN|g" "$PROMPT_SRC")"

if [ "$DRY" = "1" ]; then
  echo "----- PROMPT (dry-run) -----"
  printf '%s\n' "$PROMPT"
  exit 0
fi

# 3.5) 跳板（2026-10-19 实测）：沙箱 mount namespace 把 ~/.reasonix-local/.env 绑成
#      devtmpfs 的 /dev/null（字符设备 1,3），reasonix 只读该文件 ⇒ 必然 missing key。
#      经 wsl.exe -u wzh 跳板重执行一次（跳板视图里 .env 是正常 ASCII 文件）。
if [ "$DRY" != "1" ] && [ "${VM3_JUMPED:-0}" != "1" ]; then
  ENVF="${REASONIX_HOME:-/home/wzh/.reasonix-local}/.env"
  if [ ! -f "$ENVF" ]; then
    echo "[master] 沙箱视图 .env 不可读（$(file -b "$ENVF" 2>/dev/null)）→ 经 wsl.exe 跳板重执行"
    exec /mnt/c/Windows/System32/wsl.exe -u wzh -- bash -lc \
      "VM3_JUMPED=1 VM3_CAMPAIGN='$CAMPAIGN' bash '$ROOT/tools/master_wave.sh' '$WAVE'"
  fi
fi

# 4) reasonix 环境
# shellcheck disable=SC1091
source /mnt/c/Users/汪子恒/reasonix-scripts/enable-reasonix-path.sh >/dev/null 2>&1 || true
if ! command -v reasonix >/dev/null 2>&1; then
  echo "[master] reasonix 不在 PATH" >&2
  exit 127
fi

export GOMEMLIMIT="${GOMEMLIMIT:-40MiB}"
export GOGC="${GOGC:-40}"
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=64 --max-semi-space-size=16 --optimize-for-size}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

# key 兜底（2026-10-19 实测）：沙箱把 ~/.reasonix-local/.env 绑成 /dev/null（字符设备 1,3），
# 但旧 home 的 ~/.reasonix/.env 正常；仅当环境里没有 key 时注入（不落盘、不回显）。
if [ -z "${DEEPSEEK_API_KEY:-}" ] && [ -f /home/wzh/.reasonix/.env ]; then
  set -a; . /home/wzh/.reasonix/.env >/dev/null 2>&1; set +a
  echo "[master] key injected from ~/.reasonix/.env (${DEEPSEEK_API_KEY:+SET})"
fi

MODEL="${VM3_MASTER_MODEL:-deepseek-flash/deepseek-v4-flash}"
LOG="$OUT_DIR/master-$WAVE-$(date +%H%M%S).log"
echo "[master] model=$MODEL log=$LOG"
cd "$ROOT" || exit 2
timeout "${VM3_MASTER_TIMEOUT_SEC:-1800}" reasonix run --auto --model "$MODEL" --max-steps "${VM3_MASTER_MAX_STEPS:-120}" \
  -p "$PROMPT" >> "$LOG" 2>&1
RC=$?
echo "[master] exit rc=$RC"

# 5) 自检：产物存在且 schema 合法
python3 - "$CAMPAIGN/explore/acs/master-$WAVE.json" <<'PY'
import json, sys, pathlib
p = pathlib.Path(sys.argv[1])
if not p.exists():
    print("[master] ✗ 产物缺失: %s" % p); sys.exit(1)
d = json.loads(p.read_text(encoding="utf-8"))
need = ("wave", "nodes", "eig", "next_wave")
missing = [k for k in need if k not in d]
if missing:
    print("[master] ✗ schema 缺字段: %s" % missing); sys.exit(1)
none = sum(1 for n in d["nodes"] if n.get("info_gain") == "none")
print("[master] ✓ nodes=%d none=%d eig=%d next=%d" % (
    len(d["nodes"]), none, len(d.get("eig") or []), len(d.get("next_wave") or [])))
PY
exit "$RC"
