#!/bin/bash
# check_build_variant.sh <variant-dir> [extra -D flags...]
# 与 eigh/submit/check_build.sh 同款 g++ 语法编译（CPU 域，无 cmake / 无 NPU），
# 但目标目录可指定 → 用于 instances/VP-615/variants/* 下的变体。
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
D=$(cd "${1:?variant dir}" && pwd); shift
EXTRA="$*"
INC="-I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
-I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include \
-I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils -I$D/op_kernel -I$D/op_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 $EXTRA"
GTYPES="-include $A/include/graph/c_types.h"
cd "$D" || exit 2
echo "[1] kernel 语法编译 ($D) ${EXTRA}"
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_kernel/linalg_eigh.cpp || exit 3
echo "    ✅ kernel 语法 OK"
echo "[2] host 语法编译"
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_host/linalg_eigh.cpp || exit 4
echo "    ✅ host 语法 OK"
echo "[rc] 0"
