#!/usr/bin/env bash
# W21 上机第一棒 · 真编译门禁（eigh-clean + lstsq-v245 两个变体）
# 用法：bash remote_run.sh
# 产物：logs/（env + 每个变体的 cmake/build 日志 + build.summary）+ result.tar.gz
# 设计：只做「能不能编过」这一件事；harness/ 存在则顺带跑（当前只有 msopst 接口探测）。
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/logs" "$ROOT/outputs"
SUM="$ROOT/logs/build.summary"
: > "$SUM"

# ---- 环境 ----
source /home/developer/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null \
  || echo "WARN: set_env.sh 未找到"
{
  echo "=== ENV ==="; date; uname -m; uname -r
  cat /home/developer/image-version.txt 2>/dev/null
  echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-<unset>}"
  command -v cmake && cmake --version | head -1
  command -v npu-smi && npu-smi info | head -30 || echo "npu-smi: not found"
  echo "--- code tree ---"; find "$ROOT/code" -maxdepth 3 -type f | sort
} > "$ROOT/logs/env.log" 2>&1

# ---- A1：真编译门禁 ----
for d in "$ROOT"/code/*/; do
  v="$(basename "$d")"
  echo "[$v] start $(date +%H:%M:%S)" | tee -a "$SUM"
  cmake -S "$d" -B "$ROOT/build-$v" -DASCEND_COMPUTE_UNIT=ascend910b > "$ROOT/logs/$v.cmake.log" 2>&1
  rc_cmake=$?
  echo "[$v] cmake_rc=$rc_cmake" | tee -a "$SUM"
  cmake --build "$ROOT/build-$v" -j"$(nproc)" > "$ROOT/logs/$v.build.log" 2>&1
  rc_build=$?
  echo "[$v] build_rc=$rc_build" | tee -a "$SUM"
  # 编译成功的硬证据：custom_opp_*.run 安装包
  if ls "$ROOT/build-$v"/custom_opp_*.run >/dev/null 2>&1; then
    ls -l "$ROOT/build-$v"/custom_opp_*.run | tee -a "$SUM"
    cp -f "$ROOT/build-$v"/custom_opp_*.run "$ROOT/outputs/" 2>/dev/null || true
  else
    echo "[$v] no custom_opp run package" | tee -a "$SUM"
  fi
  # 失败时把前 40 条 error 摘出来（第一眼看这个就够）
  grep -n -m 40 -E "error:|fatal error|Error [0-9]+" "$ROOT/logs/$v.build.log" >> "$SUM" 2>/dev/null || true
  echo "" >> "$SUM"
done

# ---- B：可选 harness（存在则跑，不存在不影响门禁）----
for h in "$ROOT"/harness/*.sh; do
  [ -f "$h" ] || continue
  n="$(basename "$h" .sh)"
  echo "[harness:$n] start $(date +%H:%M:%S)" | tee -a "$SUM"
  timeout 900 bash "$h" "$ROOT" > "$ROOT/logs/$n.log" 2>&1
  echo "[harness:$n] rc=$?" | tee -a "$SUM"
done

tar czf "$ROOT/result.tar.gz" -C "$ROOT" logs outputs 2>/dev/null || true
echo "REMOTE_DONE"
echo "--- 从现在起你只需要下载 result.tar.gz ---"
ls -l "$ROOT/result.tar.gz" 2>/dev/null || echo "result.tar.gz 未生成"
