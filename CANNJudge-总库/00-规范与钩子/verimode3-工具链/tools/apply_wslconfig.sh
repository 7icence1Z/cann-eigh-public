#!/usr/bin/env bash
# apply_wslconfig.sh — 安全追加 WSL2 内存/swap 配置（幂等 + 自动备份 + dry-run）
#
# 背景（2026-10-17 裁决，见 verimode3/reports/consult-verdict-20261017.md）：
#   DeepSeek 建议 memory=8GB —— **否决**：本机 host 实为 31.36GB，现有 .wslconfig 已是
#   memory=10GB（历史决策：Windows 侧 FreeToken serve 需 21GB）。改成 8GB 是净损失。
#   Kimi 演练支持的三项才是该加的：swap=4GB / 固定 swapfile / sparseVhd=true。
#
# 用法：
#   bash tools/apply_wslconfig.sh            # dry-run，只打印将要写入的内容
#   bash tools/apply_wslconfig.sh --apply    # 真写（自动备份 .bak-<ts>）
#   bash tools/apply_wslconfig.sh --apply --force   # 已存在同键也覆盖
#
# 生效：需要 `wsl --shutdown` 后重新进入（会终止当前所有 WSL 会话）
set -uo pipefail

CFG="/mnt/c/Users/汪子恒/.wslconfig"
APPLY=0
FORCE=0
for a in "$@"; do
  case "$a" in
    --apply) APPLY=1 ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "未知参数 $a" >&2; exit 2 ;;
  esac
done

[ -f "$CFG" ] || { echo "[error] 找不到 $CFG" >&2; exit 3; }

# 目标键值（只加这三项；memory 不动）
declare -A WANT=(
  [swap]="4GB"
  [swapfile]="E:\\\\WSL\\\\swap.vhdx"
  [sparseVhd]="true"
)

# 备份
TS=$(date +%Y%m%d-%H%M%S)
BAK="$CFG.bak-$TS"

echo "=== 当前 $CFG ==="
cat "$CFG"
echo

# 计算需要追加的行
ADD=()
for k in "${!WANT[@]}"; do
  if grep -qE "^[[:space:]]*${k}[[:space:]]*=" "$CFG"; then
    if [ "$FORCE" -eq 1 ]; then
      ADD+=("$k=${WANT[$k]}")
      echo "[覆盖] $k 已存在（--force）"
    else
      echo "[跳过] $k 已存在（要覆盖加 --force）"
    fi
  else
    ADD+=("$k=${WANT[$k]}")
  fi
done

if [ ${#ADD[@]} -eq 0 ]; then
  echo "[done] 无需改动"
  exit 0
fi

echo "=== 将追加到 [wsl2] 段 ==="
printf '  %s\n' "${ADD[@]}"

if [ "$APPLY" -ne 1 ]; then
  echo
  echo "[dry-run] 未写入。确认后执行：bash $0 --apply"
  exit 0
fi

cp -p "$CFG" "$BAK" && echo "[backup] $BAK"

# 纯 bash 插入：只追加到文件末尾（.wslconfig 的 [wsl2] 段通常就在文件里；
# 若末尾已有 [experimental] 段，则插到该段之前，避免键落错段）
TMP=$(mktemp)
if grep -qE '^\[experimental\]' "$CFG"; then
  awk -v add="$(printf '%s\n' "${ADD[@]}")" '
    /^\[experimental\]/ && !done { print add; done=1 }
    { print }
  ' "$CFG" > "$TMP"
else
  cp "$CFG" "$TMP"
  printf '%s\n' "${ADD[@]}" >> "$TMP"
fi

# 校验：写完后必须仍能解析出 memory 行（防手滑清空）
if ! grep -qE '^[[:space:]]*memory[[:space:]]*=' "$TMP"; then
  echo "[error] 写入结果缺少 memory=，已中止；原文件未变" >&2
  rm -f "$TMP"
  exit 4
fi

cat "$TMP" > "$CFG"
rm -f "$TMP"
echo "[written] 完成"
echo
echo "=== 生效方式 ==="
echo "  1) 先保存好手头工作（会断所有 WSL 会话）"
echo "  2) 在 Windows 侧执行：wsl --shutdown"
echo "  3) 重新进入后核对："
echo "     findmnt -no TARGET,FSTYPE,OPTIONS /   # 仍应是 ext4"
echo "     free -m; swapon --show; grep -E 'MemTotal|SwapTotal' /proc/meminfo"
echo "  回滚：cp $BAK $CFG && wsl --shutdown"
