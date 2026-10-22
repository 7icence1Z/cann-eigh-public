#!/bin/bash
# J2 复现命令（等价 check_build.sh，指向 W25-V614-n200tile 变体）
set -uo pipefail
V=/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V614-n200tile
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH
INC="-I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-Iop_kernel -Iop_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
GTYPES="-include $A/include/graph/c_types.h"
cd "$V"
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_kernel/linalg_eigh.cpp; echo "KERNEL_RC=$?"
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_host/linalg_eigh.cpp;   echo "HOST_RC=$?"
