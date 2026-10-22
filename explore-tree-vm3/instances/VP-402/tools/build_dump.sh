#!/usr/bin/env bash
# build_dump.sh <kernel-code-dir> <tag>
# 构建带 sol/res 位模式 dump 的 CPU 仿真程序 → /tmp/vm3-VP-402-<tag>/app_dump
#
# 设计：编译参数从 lstsq 的 build_and_run_lstsq.sh 原样抽取（只读项目树），
#       main 用 gen_dump_main.py 生成的副本（也在 /tmp），项目树零改动。
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u

VAR="${1:?kernel code dir}"; TAG="${2:?tag}"
OUT="${3:-/tmp/vm3-VP-402-$TAG}"   # 沙箱 /tmp 不可用时由调用方指定 workspace 内目录
HERE=/home/wzh/go/cannjudge/lstsq/local/cpu_sim
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
OUT="/tmp/vm3-VP-402-$TAG"
TOOLS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KERNEL_SRC="$VAR/op_kernel/linalg_lstsq.cpp"
KERNEL_DIR="$VAR/op_kernel"

[ -f "$KERNEL_SRC" ] || { echo "[error] 缺 kernel: $KERNEL_SRC" >&2; exit 2; }
mkdir -p "$OUT"

python3 "$TOOLS/gen_dump_main.py" "$OUT/dump_main.cpp" >/dev/null || exit 2
eval "$(python3 "$TOOLS/extract_flags.py")" || exit 2
SHIM="-include $HERE/shim/cpu_sim_tiling_shim.h"

KERNEL_TU="$OUT/kernel_inst.cpp"
{
  echo "// 由 build_dump.sh 生成（落 /tmp）"
  echo "#include \"$KERNEL_SRC\""
  echo 'template void linalg_lstsq<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);'
} > "$KERNEL_TU"

set -e
echo "[build] kernel=$KERNEL_SRC"
g++ -std=c++17 $INC $DEF $SHIM -w -g -O0 -c "$KERNEL_TU" -o "$OUT/kernel.o"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$OUT/dump_main.cpp" -o "$OUT/main.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_dump" $LIBS
echo "[build] ok → $OUT/app_dump"
