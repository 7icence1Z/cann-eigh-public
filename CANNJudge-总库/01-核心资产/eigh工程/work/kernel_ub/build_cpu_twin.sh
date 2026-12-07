#!/bin/bash
# W1 CPU 域孪生一键构建+运行（g++ 直编，无需 cmake / 无需 NPU）
# 依据 src/scripts/cpu_twin_debug.sh 的可用配方；产物全部落在 /tmp（本机 /tmp 每次调用都是全新 tmpfs，
# 因此构建与运行必须在**同一次** bash 调用内完成）。
set -uo pipefail
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH
OUT=${1:-/tmp/w1_cpu_twin}; mkdir -p "$OUT"
HERE="$(cd "$(dirname "$0")" && pwd)"
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
-I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include \
-I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils -I$HERE"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
set -e
echo "[1/3] compile kernel (W1 header, real CANN headers + Ascend C Vector API)"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$HERE/cpu_twin_kernel.cpp" -o "$OUT/k.o"
echo "[2/3] compile host"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$HERE/cpu_twin_main.cpp" -o "$OUT/m.o"
echo "[3/3] link + run"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP "$OUT/m.o" "$OUT/k.o" -o "$OUT/app_cpu" $LIBS
( cd "$OUT" && timeout 240 ./app_cpu ) 2>&1 | grep -v "TmSim"
