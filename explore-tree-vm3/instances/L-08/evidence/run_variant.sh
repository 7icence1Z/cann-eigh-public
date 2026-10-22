#!/bin/bash
# run_variant.sh —— L-08 专用：对 kernel 源码变体做 CPU 功能仿真
#
# 与 local/cpu_sim/build_and_run_lstsq.sh 的区别：OUT 目录与 kernel 源都可参数化，
# 避免与其它实例共用硬编码的 /tmp/lstsq_cpu_sim_build 造成并发污染。
#
# 用法：
#   bash run_variant.sh --label base      --kernel <path.cpp> --m 32 --n 16 --k 4 --batch 1
#   bash run_variant.sh --label noclear   --kernel <path.cpp> --m 32 --n 16 --k 4
#
# 产物落 --out（默认 /tmp/vm3-L-08/build-<label>）。
set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u

HARNESS=/tmp/vm3-L-08/lstsq/local/cpu_sim
LABEL=""
KERNEL=""
OUT=""
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --label) LABEL="$2"; shift 2 ;;
    --kernel) KERNEL="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
[ -n "$LABEL" ] || { echo "[error] 缺 --label"; exit 2; }
[ -n "$KERNEL" ] || { echo "[error] 缺 --kernel"; exit 2; }
[ -n "$OUT" ] || OUT="/tmp/vm3-L-08/build-$LABEL"
KERNEL_DIR="$(dirname "$KERNEL")"
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}

INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$HARNESS -I$KERNEL_DIR"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
SHIM="-include $HARNESS/shim/cpu_sim_tiling_shim.h"

mkdir -p "$OUT"
KERNEL_TU="$OUT/kernel_inst.cpp"
{
  echo "// 由 run_variant.sh 生成（label=$LABEL）"
  echo "#include \"$KERNEL\""
  echo "template void linalg_lstsq<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);"
} > "$KERNEL_TU"

set -e
g++ -std=c++17 $INC $DEF $SHIM -w -g -O0 -c "$KERNEL_TU" -o "$OUT/kernel.o"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$HARNESS/cpu_sim_main.cpp" -o "$OUT/main.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_cpu" $LIBS
cd "$OUT" && ./app_cpu "${ARGS[@]+"${ARGS[@]}"}" 2>&1 | grep -v "TmSim"
