#!/bin/bash
# VP-110 一次性探针：用 /tmp 改版 main（支持 --launchcores / --sentinel）验证"部分 batch 未写"计数律。
# 只复用已编译的变体 kernel.o；不触碰 work/ 与 submit/。
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
HERE=/home/wzh/go/cannjudge/lstsq/local/cpu_sim
KEY=/home/wzh/go/cannjudge/lstsq/work/W13-V172-noinline/code/op_kernel
OUT=/tmp/vm3-VP-110-harness
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$HERE -I$KEY"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
SHIM="-include $HERE/shim/cpu_sim_tiling_shim.h"

set -e
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$OUT/cpu_sim_main_partial.cpp" -o "$OUT/main.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" /tmp/vm3-VP-110-build/kernel.o -o "$OUT/app_cpu_partial" $LIBS
echo "PARTIAL_BUILD_OK"
