#!/usr/bin/env bash
# 只探测 msopst 的真实接口，不做任何运行、不改编译结果。
# 目的：拿到真机 -h 输出后，下一轮再写真正的数值 harness（不靠猜 -i 的 json 结构）。
set -uo pipefail
ROOT="${1:-/mnt/workspace/w21}"
OUT="$ROOT/logs"
mkdir -p "$OUT"
M="${ASCEND_HOME_PATH:-/home/developer/Ascend/ascend-toolkit/latest}/python/site-packages/msopst/scripts/msopst.py"

echo "=== msopst.py 路径 ==="
ls -l "$M" 2>&1

echo; echo "=== msopst.py -h ==="; python3 "$M" -h 2>&1 | head -60
echo; echo "=== ascendc_test -h ==="; python3 "$M" ascendc_test -h 2>&1 | head -60
echo; echo "=== run -h ==="; python3 "$M" run -h 2>&1 | head -60

echo; echo "=== 官方 example / template ==="
MP="$(dirname "$M")"
ls -l "$MP/../example" 2>&1 | head -20
ls -l "$MP/../template" 2>&1 | head -20

echo; echo "=== 环境里的 op 相关工具 ==="
for t in msopgen ascendc_test op_test_frame; do
  command -v "$t" || echo "$t: not found"
done
