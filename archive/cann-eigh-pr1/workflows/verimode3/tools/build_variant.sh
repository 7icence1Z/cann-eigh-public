#!/usr/bin/env bash
# build_variant.sh <variant-code-dir> <vp-id> [cpu_sim args...]
#
# W17 通用变体构建/运行入口（只读 lstsq 项目树，产物全落 /tmp）。
#   bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W17-V73-colpivot/code VP-201 --build-only
#   bash tools/build_variant.sh .../code VP-201 --m=32 --n=16 --k=4 --batch=4 --cores=4
#
# 设计原因：build_and_run_lstsq.sh 内 HERE/PROJ/KERNEL_SRC/KERNEL_DIR 是硬编码，
#   直接复制到 /tmp 会丢 include 路径（-I$HERE）。这里用 sed 把四行替换成绝对路径后
#   生成 /tmp/vm3-<VP>-build.sh，不改动项目树。
set -uo pipefail

VAR="${1:?variant code dir}"; VP="${2:?vp id}"; shift 2
LSTSQ="/home/wzh/go/cannjudge/lstsq"
SRC="$LSTSQ/local/cpu_sim/build_and_run_lstsq.sh"
GEN="/tmp/vm3-${VP}-build.sh"
OUT="/tmp/vm3-${VP}-build"

[ -f "$VAR/op_kernel/linalg_lstsq.cpp" ] || { echo "[error] 变体缺 op_kernel/linalg_lstsq.cpp: $VAR"; exit 2; }
[ -f "$SRC" ] || { echo "[error] 缺 harness: $SRC"; exit 2; }

sed -e "s#^HERE=.*#HERE=\"$LSTSQ/local/cpu_sim\"#" \
    -e "s#^PROJ=.*#PROJ=\"$LSTSQ\"#" \
    -e "s#^KERNEL_SRC=.*#KERNEL_SRC=\"$VAR/op_kernel/linalg_lstsq.cpp\"#" \
    -e "s#^KERNEL_DIR=.*#KERNEL_DIR=\"$VAR/op_kernel\"#" \
    "$SRC" > "$GEN"

mkdir -p "$OUT"
VM3_VP="$VP" LSTSQ_CPU_SIM_OUT="$OUT" bash "$GEN" "$@"
