#!/bin/bash
# 构建/运行 canary 实验（复用 build_and_run_lstsq.sh 的 CANN 参数）
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${CANARY_OUT:-/tmp/vm3-L-02/canary/build}"
mkdir -p "$OUT"
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
set -e
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$HERE/canary_main.cpp" -o "$OUT/canary.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/canary.o" -o "$OUT/canary_app" $LIBS
echo "[built] $OUT/canary_app"
if [ "${BUILD_ONLY:-0}" = "1" ]; then exit 0; fi
cd "$OUT"
for bl in 4 16 32 40; do
  ./canary_app "$bl" 2>&1 | grep -v TmSim
done
