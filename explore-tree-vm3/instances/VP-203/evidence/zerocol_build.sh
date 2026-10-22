#!/bin/bash
# build_and_run_lstsq.sh —— lstsq CPU 仿真 harness（tikicpulib 功能仿真）
#
# 用法：
#   bash build_and_run_lstsq.sh                        # 默认 32x16x4
#   bash build_and_run_lstsq.sh --m=768 --n=384 --k=4   # 透传给 app
#   bash build_and_run_lstsq.sh --build-only
#
# 纪律：构建产物与仿真器日志一律落 /tmp（不污染项目树）。

set -uo pipefail
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u

A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
HERE="/home/wzh/go/cannjudge/lstsq/local/cpu_sim"
PROJ="/home/wzh/go/cannjudge/lstsq"
# 2026-10-18: 输出目录认 LSTSQ_CPU_SIM_OUT，并按实例隔离
#   原先硬编码 /tmp/lstsq_cpu_sim_build，多 lane 并发时会互相覆盖（同一 cwd 的 npuchk/构建产物）
OUT="${LSTSQ_CPU_SIM_OUT:-/tmp/lstsq_cpu_sim_build${VM3_VP:+-$VM3_VP}}"
KERNEL_SRC="/home/wzh/go/cannjudge/lstsq/work/W17-V76-colscale/code/op_kernel/linalg_lstsq.cpp"
KERNEL_DIR="/home/wzh/go/cannjudge/lstsq/work/W17-V76-colscale/code/op_kernel"
BUILD_ONLY=0
APP_ARGS=()

for arg in "$@"; do
  case "$arg" in
    --build-only) BUILD_ONLY=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) APP_ARGS+=("$arg") ;;
  esac
done

[ -f "$KERNEL_SRC" ] || { echo "[error] 缺 kernel: $KERNEL_SRC"; exit 2; }
mkdir -p "$OUT"

INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-I$HERE -I$KERNEL_DIR"

DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0 \
-DC_DT_FLOAT=0 -DC_DT_BF16=1"

LIBDIRS="-L$A/tools/tikicpulib/lib64/Ascend910B1 -L$A/tools/tikicpulib/lib64 -L$A/lib64 -L$A/tools/simulator/Ascend910B1/lib"
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
LIBS="-Wl,--no-as-needed -lascendc_acl_stub -lpem_davinci -lcpudebug_cceprint -lcpudebug_npuchk \
-lcpudebug_stubreg -lcpudebug -lc_sec -lstdc++ -lruntime -lregister -lerror_manager -lprofapi \
-lge_common_base -lunified_dlog -lmmpa -ldl -lascend_dump -ltiling_api -lplatform -lpthread"
SHIM="-include $HERE/shim/cpu_sim_tiling_shim.h"

echo "[1/3] 实例化包装"
if grep -q "template void linalg_lstsq" "$KERNEL_SRC"; then
  KERNEL_TU="$KERNEL_SRC"
else
  KERNEL_TU="$OUT/kernel_inst.cpp"
  {
    echo "// 由 build_and_run_lstsq.sh 生成（落 /tmp）"
    echo "#include \"$KERNEL_SRC\""
    echo "template void linalg_lstsq<float>(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);"
  } > "$KERNEL_TU"
fi

echo "[2/3] 编译 → $OUT"
set -e
g++ -std=c++17 $INC $DEF $SHIM -w -g -O0 -c "$KERNEL_TU" -o "$OUT/kernel.o"
g++ -std=c++17 $INC $DEF -w -g -O0 -c "/tmp/vm3-VP-203-zero-main.cpp" -o "$OUT/main.o"
g++ -std=c++17 $LIBDIRS -Wl,-rpath,"$RP" "$OUT/main.o" "$OUT/kernel.o" -o "$OUT/app_cpu" $LIBS

[ "$BUILD_ONLY" = "1" ] && { echo "[3/3] --build-only，跳过运行"; exit 0; }

echo "[3/3] 运行（cwd=$OUT）"
# ── npuchk 封顶 + 跑后清理（2026-10-18 事故后加）──────────────────────
# 实测：kas 加逐元素调试打印后 npuchk 单文件可涨到 14.96GB/4min。这里：
#   1) ulimit -f 给 app_cpu 的单文件设硬顶（NPUCHK_MAX_MB，默认 512MB）
#   2) trap '' XFSZ 把"超限被 SIGXFSZ 杀死"变成"写入报错、仿真继续"
#   3) 跑完默认删掉 npuchk（要留证据：KEEP_NPUCHK=1 或 NPUCHK_MAX_MB 调大）
NPUCHK_MAX_MB="${NPUCHK_MAX_MB:-512}"
(
  cd "$OUT" || exit 2
  trap '' XFSZ
  ulimit -f $(( NPUCHK_MAX_MB * 1024 )) 2>/dev/null || true
  ./app_cpu "${APP_ARGS[@]+"${APP_ARGS[@]}"}"
) 2>&1 | grep -v "TmSim"
RC=${PIPESTATUS[0]}

if [ -d "$OUT/npuchk" ]; then
  NPUCHK_SZ=$(du -sh "$OUT/npuchk" 2>/dev/null | cut -f1)
  if [ "${KEEP_NPUCHK:-0}" = "1" ]; then
    echo "[npuchk] 保留 $NPUCHK_SZ（KEEP_NPUCHK=1，上限 ${NPUCHK_MAX_MB}MB/文件）"
  else
    echo "[npuchk] 清理 $NPUCHK_SZ（上限 ${NPUCHK_MAX_MB}MB/文件；要留证据设 KEEP_NPUCHK=1）"
    rm -rf "$OUT/npuchk"
  fi
fi

exit "$RC"
