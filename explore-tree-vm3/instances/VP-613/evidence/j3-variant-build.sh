#!/bin/bash
# [VP-613] 变体本地 CPU 域语法编译：与 submit/check_build.sh（VP-611 同款）完全一致，仅把 D 指向变体目录。
# 用法: bash build.sh [变体目录]
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH
D=${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}; D=$(cd "$D" && pwd); cd "$D"
INC="-I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
-I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include \
-I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils -Iop_kernel -Iop_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
GTYPES="-include $A/include/graph/c_types.h"
echo "[1] kernel 语法编译 ($D)"; g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_kernel/linalg_eigh.cpp; echo "    kernel rc=$?"
echo "[2] host 语法编译 ($D)";   g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_host/linalg_eigh.cpp; echo "    host rc=$?"
