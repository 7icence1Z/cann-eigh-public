#!/bin/bash
# build.sh —— Ascend C Vector API 探针：g++ 直编（无 cmake），复用项目已验证的 CPU 域孪生配方
#   配方来源：/home/wzh/go/cannjudge/eigh/src/scripts/cpu_twin_debug.sh（INC/DEF/LIBDIRS/RP/LIBS 逐字复用）
#   产物全部落在 /tmp，不污染源码树。
#   用法： bash work/kernel_ub/probe/build.sh [OUTDIR] [testId ...]
#          （给出 testId 时只跑这些 test；不给则跑全部）
set -uo pipefail
set +u                      # set_env.sh 内部引用未定义变量
source /home/wzh/go/ascend/cann/set_env.sh
set -u
A=$ASCEND_HOME_PATH
OUT=${1:-/tmp/w1_probe_build}; shift || true
mkdir -p "$OUT"
HERE=$(cd "$(dirname "$0")" && pwd)

INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

set -e
echo "[1/3] compile probe kernel"
g++ -std=c++17 $INC $DEF -g -O0 -c "$HERE/probe_kernel.cpp" -o "$OUT/pk.o"
echo "[2/3] compile probe host"
g++ -std=c++17 $INC $DEF -g -O0 -c "$HERE/probe_main.cpp" -o "$OUT/pm.o"
echo "[3/3] link"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP "$OUT/pm.o" "$OUT/pk.o" -o "$OUT/app_probe" $LIBS
# 仿真器会在 cwd 生成 cceprint/ npuchk/ stub_reg.log —— 必须 cd 到 /tmp 下运行
echo "[run]"
( cd "$OUT" && timeout 900 ./app_probe "$@" ) >"$OUT/run.out" 2>&1
rc=$?
echo "[run-exit] $rc"
grep -v "TmSim" "$OUT/run.out" || true
exit 0
