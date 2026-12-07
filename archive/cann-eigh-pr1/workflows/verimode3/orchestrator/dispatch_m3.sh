#!/usr/bin/env bash
# dispatch_m3.sh <vp-id> <brief-path> <instance-dir>
#
# 一个 verimode3 实例 = 一个 headless reasonix 会话（标准模式三完整循环）。
# 纪律：实例只写自己的 instance-dir；提交由 submit/worker.py 串行完成，实例不得直连平台。
set -uo pipefail

VP="${1:?vp-id}"
# 一律转绝对路径：脚本后面会 cd 进实例目录，相对路径会失效（已踩）
BRIEF="$(cd "$(dirname "$2")" 2>/dev/null && pwd)/$(basename "$2")"
mkdir -p "$3"
IDIR="$(cd "$3" && pwd)"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# ── 资源闸门（RAM/磁盘/实例数/STOP）─────────────────────────────────
# 2026-10-18: 实例数/内存门槛可由环境变量放开（20 并行：VM3_MAX_INSTANCES=20）
if ! python3 "$ROOT/tools/res_gate.py" \
     --max-instances "${VM3_MAX_INSTANCES:-10}" \
     --min-ram-gb "${VM3_MIN_RAM_GB:-4.5}" \
     --json >/tmp/vm3_res_${VP}.json 2>&1; then
  rc=$?
  echo "[dispatch] 资源闸门拒绝 rc=$rc：$(cat /tmp/vm3_res_${VP}.json)"
  echo "$rc" > "$IDIR/.exit"
  exit "$rc"
fi

[ -d "$IDIR" ] || mkdir -p "$IDIR"
mkdir -p "$ROOT/state/pids" "$IDIR/logs"
cd "$IDIR" || exit 2

# ── reasonix 环境（key/PATH 解析必须）───────────────────────────────
# shellcheck disable=SC1091
source /mnt/c/Users/汪子恒/reasonix-scripts/enable-reasonix-path.sh >/dev/null 2>&1 || true
if ! command -v reasonix >/dev/null 2>&1; then
  echo "[dispatch] reasonix 不在 PATH" | tee -a "$IDIR/logs/dispatch.log"
  echo 127 > "$IDIR/.exit"
  exit 127
fi

echo $$ > "$ROOT/state/pids/${VP}.pid"
LOG="$IDIR/logs/dispatch.log"
echo "===== $(date -Is) dispatch $VP =====" >> "$LOG"

# 2026-10-18 11:00 更正：go-pool/deepseek-v4.1-flash 已不可用（桥返回 400
#   "Model is unavailable"；7789 的真实 provider 名是 opencode-go-dsv41，而它 150s 挂死）。
#   实测可用且行为正确：deepseek-flash/deepseek-v4-flash（官方直连，4s 完成真实工具调用）。
#   注意 gateway/deepseek-v4-pro 虽 rc=0，但输出 <|DSML|> 伪工具调用（模型漂移）⇒ 禁用。
MODEL_FLAG="--model ${VM3_MODEL:-deepseek-flash/deepseek-v4-flash}"
# RAM 硬顶（2026-10-17：DeepSeek 方案 × Kimi 云端沙箱演练后收敛的数值）
#   GOMEMLIMIT/GOGC：reasonix 是 Go 二进制（file 实测 ELF），Go1.19+ 支持软上限
#   Node 64MB：Kimi 沙箱实测——默认堆 1580MB 才 OOM；64MB 上限把爆炸半径缩 15 倍，
#              但"只有上限没有上下文裁剪"会确定性崩溃（102MB OOM）⇒ 上限与裁剪必须成对
#   MALLOC_ARENA_MAX=2：多线程 python 的 glibc arena 上限，省 100~300MB/进程
export GOMEMLIMIT="${GOMEMLIMIT:-40MiB}"
export GOGC="${GOGC:-40}"
export NODE_OPTIONS="${NODE_OPTIONS:---max-old-space-size=64 --max-semi-space-size=16 --optimize-for-size}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export PYTHONMALLOC="${PYTHONMALLOC:-malloc}"
export VM3_VP="$VP"
export VM3_INSTANCE_DIR="$IDIR"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"

# ── 单文件写入硬顶 + 超限不杀进程（2026-10-18 事故后加）────────────────
# 事故：某 lane 为定位 507035 给 kernel 加逐元素调试打印，npuchk 转储涨到
#       14.96 GB / 4 分钟；20 lane 聚合 ~1.2 GB/s，把承载 VHDX 的宿主 D: 盘
#       （当时仅剩 13GB）写满 → 客机 I/O 报错、进程连环崩溃、WSL 实例创建恒 E_FAIL。
# 处置：ulimit -f 给单文件设硬顶；trap '' XFSZ 让超限的 write() 返回 EFBIG
#       （实测：不加 trap 会被 SIGXFSZ 静默杀死；加了则报 "File too large" 后继续跑）。
#       npuchk 的更紧上限（512MB）由 build_and_run_lstsq.sh 单独施加。
trap '' XFSZ
VM3_MAX_FILE_MB="${VM3_MAX_FILE_MB:-1024}"
ulimit -f $(( VM3_MAX_FILE_MB * 1024 )) 2>/dev/null || \
  echo "[dispatch] WARN: 无法设置 ulimit -f（当前 $(ulimit -f)）" >> "$LOG"

timeout "${VM3_TIMEOUT_SEC:-10800}" reasonix run --auto $MODEL_FLAG --max-steps "${VM3_MAX_STEPS:-200}" \
  -p "$(cat "$BRIEF")" >> "$LOG" 2>&1
RC=$?
echo "$RC" > "$IDIR/.exit"
rm -f "$ROOT/state/pids/${VP}.pid"
echo "===== $(date -Is) exit rc=$RC =====" >> "$LOG"

# ── 跑后清理调试转储（2026-10-18）────────────────────────────────────
# npuchk 只对"本次运行"有价值，跨 run 累积会吃掉宿主盘。默认删；要留证据设 KEEP_NPUCHK=1。
if [ "${KEEP_NPUCHK:-0}" != "1" ]; then
  # 转储可能在任意深度（实测 /tmp/vm3-L-15/build/npuchk），故用 find 限定深度与归属；
  # 只清本实例名下的目录，绝不跨实例误删。
  while IFS= read -r d; do
    [ -n "$d" ] || continue
    sz=$(du -sh "$d" 2>/dev/null | cut -f1)
    rm -rf "$d" && echo "[dispatch] 清理转储 ${sz:-?}  $d" >> "$LOG"
  done < <(find /tmp -maxdepth 4 -type d -name npuchk \
             \( -path "/tmp/vm3-${VP}/*" -o -path "/tmp/lstsq_cpu_sim_build-${VP}/*" \) \
             -print 2>/dev/null)
  # libcpudebug.so 每次仿真会写 64MB 级内存镜像 /tmp/tmpfile_<pid>_<pid>（该文件名不带
  # 实例标识，无法按 lane 归属）。只清"3 小时以上未改动"的，避免误删并发 lane 正在写的。
  # 实测 2026-10-14..18 累积 12591 个 / 134.3GB，是撑爆宿主盘的最大单项。
  stale=$(find /tmp -maxdepth 1 -type f -name "tmpfile_*" -mmin +180 -print -delete 2>/dev/null | wc -l)
  [ "${stale:-0}" -gt 0 ] && echo "[dispatch] 清理陈旧仿真镜像 ${stale} 个" >> "$LOG"
else
  echo "[dispatch] KEEP_NPUCHK=1，保留转储" >> "$LOG"
fi
exit "$RC"
