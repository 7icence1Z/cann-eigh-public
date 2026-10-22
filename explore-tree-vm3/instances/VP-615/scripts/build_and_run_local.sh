#!/bin/bash
# build_and_run.sh —— eigh CPU 仿真 harness（官方模板形态）一键构建 + 运行
#
# 依据：docs/架构契约-官方原型.md §7（CPU 域运行产物必须落 /tmp）、§8（环境坐标）
# 本机**无 cmake** → g++ 直编 + tikicpulib 功能仿真。
#
# 用法：
#   bash build_and_run.sh [options]
#     --kernel=stub|official|<path.cpp>   被测 kernel（默认 stub）
#     --tiling-dir=<dir>                  tiling 头所在目录（默认 ref_kernel）
#     --n=<N> --batch=<B> --uplo=L|U --cores=<K> --tol=<T> --max-sweeps=<S>
#     --case=random|blocks|diag|identity  用例类型（默认 random）
#     --mode=aiv|mix                      SetKernelMode（默认 aiv，见 README §3）
#     --retries=<R> --repeat=<R>          GM 回读重试上限 / 墙钟重复次数
#     --allow-empty                       官方空骨架：接受「无产出」
#     --no-reorth                         消融实验：关掉 MGS（契约 §6 用）
#     --probe[=fork|fork2|where|overlap]  只跑取证探针（默认 fork）
#     --build-only                        只编译不运行
#     --out=<dir>                         构建目录（默认 /tmp/eigh_cpu_sim_build）
#     --keep-cwd                          透传给 harness：不切到 /tmp（默认会切）
#
# ★纪律：cceprint/ npuchk/ stub_reg.log 由仿真器写在 **cwd**，
#        故一律 `cd` 到 /tmp 下的构建目录再执行，绝不污染项目树。

set -uo pipefail
set +u                                   # set_env.sh 内部引用未定义变量，先关 nounset
source /home/wzh/go/ascend/cann/set_env.sh
set -u

A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
HERE="/home/wzh/go/cannjudge/eigh/work/cpu_sim"
PROJ="/home/wzh/go/cannjudge/eigh"

KERNEL=stub
TILING_DIR="$HERE/ref_kernel"
OUT=/tmp/eigh_cpu_sim_build
MODE_RUN=1
BUILD_ONLY=0
PROBE_ONLY=0
PROBE_NAME=fork
NO_REORTH_DEF=""      # 为空=正常（含 MGS）；否则追加 -DCPU_SIM_NO_REORTH=1
HARNESS_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --kernel=*)      KERNEL="${1#*=}" ;;
    --tiling-dir=*)  TILING_DIR="${1#*=}" ;;
    --out=*)         OUT="${1#*=}" ;;
    --build-only)    BUILD_ONLY=1 ;;
    --no-reorth)     NO_REORTH_DEF="-DCPU_SIM_NO_REORTH=1" ;;
    --probe)         PROBE_ONLY=1 ;;
    --probe=*)       PROBE_ONLY=1; PROBE_NAME="${1#*=}" ;;
    --keep)          : ;;
    -h|--help)       sed -n '2,23p' "$0"; exit 0 ;;
    --n=*|--batch=*|--uplo=*|--cores=*|--tol=*|--max-sweeps=*|--case=*|--mode=*|--retries=*|--repeat=*|--allow-empty|--quiet|--keep-cwd)
                     HARNESS_ARGS+=("$1") ;;
    *) echo "[warn] 未知参数 $1（将透传给 harness）"; HARNESS_ARGS+=("$1") ;;
  esac
  shift
done

# ---- 解析 --kernel ----
KERNEL_SRC=""
KERNEL_TAG=""
case "$KERNEL" in
  stub)     KERNEL_SRC="$HERE/ref_kernel/linalg_eigh_stub.cpp"; KERNEL_TAG="stub(官方形态桩)" ;;
  official) KERNEL_SRC="$PROJ/official-template/op_kernel/linalg_eigh.cpp"; KERNEL_TAG="official(官方空骨架)"
            TILING_DIR="$PROJ/official-template/op_kernel"
            HARNESS_ARGS+=(--allow-empty --retries=2) ;;
  *)        KERNEL_SRC="$KERNEL"; KERNEL_TAG="custom:$KERNEL" ;;
esac
[ -f "$KERNEL_SRC" ] || { echo "[error] kernel 源文件不存在: $KERNEL_SRC"; exit 2; }

mkdir -p "$OUT"

INC="-I$TILING_DIR -I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$HERE -I$HERE/ref_kernel -I$PROJ/official-template/op_kernel"

# ★C_DT_FLOAT / C_DT_BF16 由 ASC 构建期代码生成注入，纯 g++ 下缺失
#   （契约 §3.2 说的就是这件事）。但 CANN 9.0.0 **自带**
#   $A/include/ascendc/host_api/tiling/template_argument.h，只要补上这两个常量即可编译，
#   **无需 shadow 任何 CANN 头**（本 harness 因此不修改、不覆盖任何官方头文件）。
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1 ${NO_REORTH_DEF}"

LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"

# ★两个 shim：官方形态 kernel 在纯 g++ 下必须靠它们才能编译（见 shim/ 内注释）
SHIM="-include $HERE/shim/cpu_sim_tiling_shim.h"

echo "[1/2] 编译"
echo "      kernel     = $KERNEL_TAG"
echo "      tiling 真源 = $TILING_DIR/linalg_eigh_tiling.h"
echo "      build dir  = $OUT"

set -e
if [ "$PROBE_ONLY" = "1" ]; then
  # probe 名 → 源文件：fork / fork2（真因定位）/ where（GM/UB 地址）/ overlap（UB 越界清零）
  g++ -std=c++17 $INC $DEF -w -g -O0 -c "$HERE/tools/probe_$PROBE_NAME.cpp" -o "$OUT/probe.o"
  g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/probe.o" -o "$OUT/probe" $LIBS
  echo "[2/2] 运行探针 probe_$PROBE_NAME（cwd=$OUT，产物落 /tmp）"
  cd "$OUT" && ./probe "${PROBE_RUNS:-8}" "${PROBE_BLOCKS:-1}" 2>&1 | grep -v "TmSim"
  exit 0
fi

# ★显式实例化：官方（及多数第三方）kernel 是模板入口但**没有**显式实例化，
#   host 侧只声明模板 → 链接期 undefined reference。
#   处理：源文件里没有显式实例化时，**在 /tmp 生成一个包装 TU** 补上，
#   **不修改被编译的原件**（官方文件必须保持原样）。
if grep -q "template void linalg_eigh" "$KERNEL_SRC"; then
  KERNEL_TU="$KERNEL_SRC"
else
  KERNEL_TU="$OUT/kernel_inst.cpp"
  {
    echo "// 由 build_and_run.sh 生成（落 /tmp，不污染项目树）"
    echo "#include \"$KERNEL_SRC\""
    echo "template void linalg_eigh<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);"
  } > "$KERNEL_TU"
  echo "      实例化包装 = $KERNEL_TU  （补 linalg_eigh<float> 显式实例化）"
fi

g++ -std=c++17 $INC $DEF $SHIM -w -g -O0 -c "$KERNEL_TU" -o "$OUT/kernel.o"
LOCAL_MAIN="/home/wzh/go/verimode3/instances/VP-615/scripts/cpu_sim_main_local.cpp"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "$LOCAL_MAIN" -o "$OUT/main.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_cpu" $LIBS
echo "[2/2] 运行（cwd=$OUT —— cceprint/ npuchk/ stub_reg.log 落 /tmp，不污染项目树）"
[ "$BUILD_ONLY" = "1" ] && { echo "      --build-only，跳过运行"; exit 0; }

cd "$OUT" && ./app_cpu "${HARNESS_ARGS[@]+"${HARNESS_ARGS[@]}"}" 2>&1 | grep -v "TmSim"
