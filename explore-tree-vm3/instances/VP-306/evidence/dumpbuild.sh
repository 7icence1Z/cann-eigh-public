#!/usr/bin/env bash
# W19-VP-306 私有：用 /tmp 下的 harness 副本（带 solution dump）构建/运行任意变体。
# 用法：bash /tmp/vm3-VP-306-dumpbuild.sh <code-dir> <tag> [sim args...]
set -uo pipefail
VAR="${1:?code dir}"; TAG="${2:?tag}"; shift 2
LSTSQ="/home/wzh/go/cannjudge/lstsq"
SRC="/tmp/vm3-VP-306-dumpharness/build_and_run_lstsq.sh"
GEN="/tmp/vm3-VP-306-dumpbuild-$TAG.sh"
OUT="/tmp/vm3-VP-306-dumpbuild-$TAG"
sed -e "s#^HERE=.*#HERE=\"/tmp/vm3-VP-306-dumpharness\"#" \
    -e "s#^PROJ=.*#PROJ=\"$LSTSQ\"#" \
    -e "s#^KERNEL_SRC=.*#KERNEL_SRC=\"$VAR/op_kernel/linalg_lstsq.cpp\"#" \
    -e "s#^KERNEL_DIR=.*#KERNEL_DIR=\"$VAR/op_kernel\"#" \
    "$SRC" > "$GEN"
mkdir -p "$OUT"
VM3_VP="VP-306-$TAG" LSTSQ_CPU_SIM_OUT="$OUT" bash "$GEN" "$@"
