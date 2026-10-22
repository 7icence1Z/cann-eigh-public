#!/usr/bin/env bash
# VP-513 dump 对拍跑法：把一个 code 目录编译+仿真，并落 --dump 的逐元素位级 dump。
#
#   bash run_dump.sh <code-dir> <tag> [sim args...]
#   例：bash run_dump.sh /home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code base --m=128 --n=64 --k=4 --batch=1 --cores=1 --retries=1
#
# 纪律：完全不改项目树 —— 把 local/cpu_sim（含 shim）整目录复制到 /tmp，patch 那份副本，
#       再把 build_and_run_lstsq.sh 的 HERE/PROJ/KERNEL_SRC/KERNEL_DIR 用 sed 指到 /tmp 与变体目录。
set -uo pipefail

VAR="${1:?code dir}"; TAG="${2:?tag}"; shift 2
LSTSQ="/home/wzh/go/cannjudge/lstsq"
ROOT=/tmp/vm3-VP-513-dump
H="$ROOT/h"
GEN="$ROOT/build-$TAG.sh"
OUT="$ROOT/build-$TAG"

mkdir -p "$ROOT"
if [ ! -f "$H/cpu_sim/cpu_sim_main.cpp" ]; then
  mkdir -p "$H"
  cp -r "$LSTSQ/local/cpu_sim" "$H/cpu_sim"
  python3 /home/wzh/go/verimode3/instances/VP-513/evidence/patch_cpu_sim_dump_v513.py || exit 3
fi
mkdir -p "$OUT"

sed -e "s#^HERE=.*#HERE=\"$H/cpu_sim\"#" \
    -e "s#^PROJ=.*#PROJ=\"$LSTSQ\"#" \
    -e "s#^KERNEL_SRC=.*#KERNEL_SRC=\"$VAR/op_kernel/linalg_lstsq.cpp\"#" \
    -e "s#^KERNEL_DIR=.*#KERNEL_DIR=\"$VAR/op_kernel\"#" \
    "$LSTSQ/local/cpu_sim/build_and_run_lstsq.sh" > "$GEN"

VM3_VP="VP-513-dump-$TAG" LSTSQ_CPU_SIM_OUT="$OUT" bash "$GEN" "$@"
