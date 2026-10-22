#!/bin/bash
# CPU 域孪生调试一键回归（无 NPU / 无 cmake 依赖，用 g++ 直编）
# 依据：/home/wzh/go/cannjudge/eigh/docs/调研-AscendC工程范式.md §3.2 / §3.10
set -uo pipefail
set +u                      # set_env.sh 内部引用了未定义变量，先关闭 nounset
source /home/wzh/go/ascend/cann/set_env.sh
set -u
A=$ASCEND_HOME_PATH
OUT=${1:-/tmp/cpu_twin_build}; mkdir -p "$OUT"
cd "$(dirname "$0")/.."

INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-Iop_kernel -Iop_host"
DEF="${DIAG:+-DEIGH_CPU_TWIN_DIAG=1} -DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

set -e
echo "[1/3] compile kernel"
g++ -std=c++17 $INC $DEF -g -O0 -c op_kernel/eigh_kernel.cpp -o "$OUT/k.o"
echo "[2/3] compile host (tiling + twin main)"
g++ -std=c++17 $INC $DEF -g -O0 -c op_host/eigh_tiling.cpp -o "$OUT/t.o"
g++ -std=c++17 $INC $DEF -g -O0 -c tests/cpu_twin_main.cpp -o "$OUT/m.o"
echo "[3/3] link + run"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP "$OUT/m.o" "$OUT/t.o" "$OUT/k.o" -o "$OUT/app_cpu" $LIBS
# 仿真器会在 cwd 生成 cceprint/ npuchk/ stub_reg.log —— 切到 $OUT 运行，避免污染源码树
( cd "$OUT" && ./app_cpu ) 2>&1 | grep -v "TmSim"
