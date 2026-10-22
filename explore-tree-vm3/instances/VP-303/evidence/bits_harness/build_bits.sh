#!/bin/bash
# VP-303 bits harness：用指定 kernel.o 链接带位打印的 main 副本
# 用法: build_bits.sh <kernel.o 路径> <输出可执行名>
set -euo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
HERE=/home/wzh/go/cannjudge/lstsq/local/cpu_sim
KERNEL_DIR=/home/wzh/go/cannjudge/lstsq/work/W19-V303-ccomp/code/op_kernel
OUT=/tmp/vm3-VP-303-bits
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$HERE -I$KERNEL_DIR"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

mkdir -p "$OUT"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$OUT/main_bits.cpp" -o "$OUT/main_bits.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main_bits.o" "$1" -o "$OUT/$2" $LIBS
echo "[ok] $OUT/$2"
