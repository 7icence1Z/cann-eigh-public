#!/usr/bin/env bash
# W24-VP-603: 用带 dump 的 main 编译指定变体 kernel（产物落 /tmp/vm3-VP-603-dump-<tag>）
set -euo pipefail
VAR="${1:?variant code dir}"; TAG="${2:?tag}"
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
HERE=/home/wzh/go/cannjudge/lstsq/local/cpu_sim
OUT=/tmp/vm3-VP-603-dump-$TAG
mkdir -p "$OUT"
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$HERE -I$VAR/op_kernel"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
SHIM="-include $HERE/shim/cpu_sim_tiling_shim.h"
cat > "$OUT/kernel_inst.cpp" <<EOF
#include "$VAR/op_kernel/linalg_lstsq.cpp"
template void linalg_lstsq<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);
EOF
g++ -std=c++17 $INC $DEF $SHIM -w -g -O0 -c "$OUT/kernel_inst.cpp" -o "$OUT/kernel.o"
g++ -std=c++17 $INC $DEF -w -g -O0 -c /tmp/vm3-VP-603-dump_main.cpp -o "$OUT/main.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_cpu" $LIBS
echo "[ok] $OUT/app_cpu"
