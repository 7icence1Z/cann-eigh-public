#!/bin/bash
# VP-611 构建：指定 kernel 路径 + 自定义 sim_main，产物到 /tmp，绝不改 submit/code
# 用法: build_app.sh <kernel.cpp> <outdir> [kernel_incdir]
set -uo pipefail
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH
KERN=$(readlink -f "$1"); OUT="$2"; KINC=${3:-$(dirname "$KERN")}
ROOT=/home/wzh/go/cannjudge/eigh
SIM=/tmp/vm3-VP-611-sim/sim_main_ext.cpp
mkdir -p "$OUT"
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$KINC -I$ROOT/submit/code/op_kernel"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=27 -DEIGH_KERNEL_PATH=\"$KERN\""
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
set -e
g++ -std=c++17 $INC $DEF -g -O2 -c $ROOT/work/dstedc/sim/instantiate.cpp -o "$OUT/k.o" 2>/dev/null
g++ -std=c++17 $INC $DEF -g -O2 -c $SIM -o "$OUT/m.o" 2>/dev/null
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP "$OUT/m.o" "$OUT/k.o" -o "$OUT/app" $LIBS 2>/dev/null
echo "built $OUT/app from $KERN"
