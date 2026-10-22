#!/bin/bash
# [VP-613] 本地 CPU 仿真驱动：harness 副本（/tmp）+ 变体 kernel
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
S=/tmp/vm3-VP-613-sim
V=${VARIANT_DIR:-/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V613-n256tile}
OUT=${OUT:-$S/build}; mkdir -p "$OUT"
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$S -I$S/shim -I$V/op_kernel"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"
SHIM="-include $S/shim/cpu_sim_tiling_shim.h"
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/x86_64-linux/lib64 -L$A/tools/simulator/Ascend910B1/lib -L$A/x86_64-linux/devlib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/x86_64-linux/lib64:$A/tools/simulator/Ascend910B1/lib:$A/x86_64-linux/devlib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
{
  echo "// [VP-613] 由 run.sh 生成（落 /tmp）"
  echo "#include \"$V/op_kernel/linalg_eigh.cpp\""
  echo "template void linalg_eigh<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);"
} > "$OUT/kernel_inst.cpp"
set -e
echo "[1] compile kernel ($V)"; g++ -std=c++17 $INC $DEF $SHIM -w -g -O0 -c "$OUT/kernel_inst.cpp" -o "$OUT/kernel.o"; echo "    kernel.o rc=$?"
echo "[2] compile harness";       g++ -std=c++17 $INC $DEF -w -g -O0 -c "$S/cpu_sim_main.cpp" -o "$OUT/main.o"; echo "    main.o rc=$?"
echo "[3] link";                  g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_cpu" $LIBS; echo "    link rc=$?"
[ "${BUILD_ONLY:-0}" = "1" ] && { echo "build-only done"; exit 0; }
cd "$OUT" && export LD_LIBRARY_PATH="$RP:${LD_LIBRARY_PATH:-}" && CPU_SIM_RUN_DIR=$OUT ./app_cpu "$@" 2>&1 | grep -v "TmSim"
