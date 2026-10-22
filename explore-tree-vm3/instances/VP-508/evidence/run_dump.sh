#!/bin/bash
# VP-508 J4: 三版本（base=V228原样 / prev=V228去置0 / v508=整链two-float）× 两 shape 落 dump
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
H=/tmp/vm3-VP-508-dump/h/local/cpu_sim
D=/tmp/vm3-VP-508-dump
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$H"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
SHIM="-include $H/shim/cpu_sim_tiling_shim.h"

BASE=/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code/op_kernel
PREV=/tmp/vm3-VP-508-prev/code/op_kernel
V508=/home/wzh/go/cannjudge/lstsq/work/W23-V508-fullff/code/op_kernel

build_one() {
  local NAME=$1 KD=$2
  local OUT=$D/out/$NAME
  mkdir -p "$OUT"
  { echo "#include \"$KD/linalg_lstsq.cpp\""
    echo "template void linalg_lstsq<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);"
  } > "$OUT/kernel_inst.cpp"
  g++ -std=c++17 $INC -I"$KD" $DEF $SHIM -w -g -O0 -c "$OUT/kernel_inst.cpp" -o "$OUT/kernel.o" || return 1
  g++ -std=c++17 $INC -I"$KD" $DEF -w -g -O0 -c "$H/cpu_sim_main.cpp" -o "$OUT/main.o" || return 1
  g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_cpu" $LIBS || return 1
  echo "[build] $NAME ok"
}

build_one base "$BASE" || exit 1
build_one prev "$PREV" || exit 1
build_one v508 "$V508" || exit 1

run_one() { # name tag m n extra...
  local NAME=$1 TAG=$2 M=$3 N=$4
  shift 4
  local OUT=$D/out/$NAME
  ( cd "$OUT" && ./app_cpu --m=$M --n=$N --k=4 --batch=1 --cores=1 "$@" \
      --dump=$D/out/dump/dump_${NAME}_${TAG}.txt ) 2>&1 | grep -Ev "TmSim|npuchk"
}

for spec in "128 64 m128n64" "192 96 m192n96"; do
  set -- $spec
  M=$1; N=$2; TAG=$3
  echo "===== shape m=$M n=$N k=4 batch=1 ====="
  echo "--- base (V228 原样，nk-1 置 0) ---";  run_one base "$TAG" $M $N --retries=1
  echo "--- prev (V228 去置 0) ---";           run_one prev "$TAG" $M $N --retries=1
  echo "--- v508 (整链 two-float) ---";        run_one v508 "$TAG" $M $N
done
