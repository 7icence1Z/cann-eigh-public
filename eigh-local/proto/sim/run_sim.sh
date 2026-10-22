#!/bin/bash
# proto CPU 域仿真一键编译运行（无 NPU / 无 cmake，g++ 直编）
# 用法： bash proto/sim/run_sim.sh [n] [batch] [uplo] [cores]
set -uo pipefail
set +u; source /home/wzh/go/ascend/cann/set_env.sh; set -u
A=$ASCEND_HOME_PATH
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
OUT=${OUT:-/tmp/proto_sim_build}; mkdir -p "$OUT"
cd "$ROOT"

INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-Iproto/op_kernel"
DEF="-DEIGH_CPU_DIAG=1 -DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=27"
# ↑ C_DT_FLOAT/C_DT_BF16 的真实定义在 $A/x86_64-linux/include/graph/c_types.h
#   （C_DT_FLOAT=0 @L17, C_DT_BF16=27 @L44）。真机构建时由 ASC 代码生成注入；
#   CPU 仿真域需等效提供，否则 tiling_key_linalg_eigh.h 报 undeclared。**不改提交件**。
LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

set -e
echo "[1/2] compile proto kernel"
# 注意：编译 sim/instantiate.cpp（内含 kernel 源码 + 显式实例化），而非 kernel .cpp 本身，
# 以避免"模板未实例化"的未定义符号（真机由 ASC code-gen 处理）。
g++ -std=c++17 $INC $DEF -g -O2 -c proto/sim/instantiate.cpp -o "$OUT/k.o"
echo "[2/2] compile + link sim"
g++ -std=c++17 $INC $DEF -g -O2 -c proto/sim/cpu_sim_main.cpp -o "$OUT/m.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,$RP "$OUT/m.o" "$OUT/k.o" -o "$OUT/app" $LIBS
# 仿真器在 cwd 生成 cceprint/ npuchk/ stub_reg.log → 切到 $OUT 运行，避免污染源码树
( cd "$OUT" && ./app "$@" ) 2>&1 | grep -v "TmSim"
