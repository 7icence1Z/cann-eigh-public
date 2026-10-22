#!/bin/bash
# submit 工程 CPU 域语法编译检查（无 cmake / 无 NPU）
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH
OUT=${1:-/tmp/submit_check}; mkdir -p "$OUT"
D=$(cd "$(dirname "$0")/code" && pwd); cd "$D"
INC="-I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
-I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include \
-I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils -Iop_kernel -Iop_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
# C_DT_* 枚举定义在 graph/c_types.h（tiling_key_linalg_eigh.h 依赖）；CPU 语法检查需显式 -include
GTYPES="-include $A/include/graph/c_types.h"
echo "[1] kernel 语法编译"; g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_kernel/linalg_eigh.cpp && echo "    ✅ kernel 语法 OK"
echo "[2] host 语法编译";   g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_host/linalg_eigh.cpp && echo "    ✅ host 语法 OK"
