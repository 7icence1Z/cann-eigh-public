#!/bin/bash
# VP-602 复现脚本（全部产物落 /tmp/vm3-VP-602-*，项目树只读）
#   1) 官方入口 build_variant.sh 编译 A / B（J2 rc=0）
#   2) compliance_check.py 静态扫描 A / B
#   3) 自建 dump harness（给 cpu_sim_main 的 /tmp 副本加 --dump），编译 4 个 kernel
#   4) 多 shape 仿真 + 逐元素 dump（J2/J3/J5 数据源）
set -uo pipefail

VP=VP-602
D=/tmp/vm3-VP-602-dump
W=/home/wzh/go/cannjudge/lstsq/work/W24-V602-lastslot-2f
BASE=/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code
EVD=/home/wzh/go/verimode3/instances/VP-602/evidence
LSTSQ=/home/wzh/go/cannjudge/lstsq

mkdir -p "$EVD" "$D/out/dump"

echo "===== [1] 官方入口编译（build_variant.sh --build-only）====="
for V in code b-code; do
  NAME=$([ "$V" = code ] && echo A || echo B)
  LOG="$EVD/build_${NAME}.log"
  bash /home/wzh/go/verimode3/tools/build_variant.sh "$W/$V" $VP --build-only >"$LOG" 2>&1
  RC=$?
  cp -r /tmp/vm3-VP-602-build "$D/out/official_$NAME" 2>/dev/null
  echo "[build] variant $NAME ($V) rc=$RC  -> $LOG"
  tail -3 "$LOG"
done

echo "===== [2] compliance_check ====="
{
  for V in code b-code b2-code; do
    echo "--- $V ---"
    python3 $LSTSQ/tools/compliance_check.py "$W/$V"
    echo "rc=$?"
  done
} >"$EVD/compliance.log" 2>&1
cat "$EVD/compliance.log"

echo "===== [3] 准备 dump harness（/tmp 副本）====="
mkdir -p "$D/h/local/cpu_sim"
cp "$LSTSQ/local/cpu_sim/cpu_sim_main.cpp" "$D/h/local/cpu_sim/"
cp "$LSTSQ/local/cpu_sim/cpu_sim_tiling.h" "$D/h/local/cpu_sim/" 2>/dev/null
cp -r "$LSTSQ/local/cpu_sim/shim" "$D/h/local/cpu_sim/"
# 给副本加 --dump=<path>
python3 - "$D/h/local/cpu_sim/cpu_sim_main.cpp" <<'PY'
import sys
SRC = sys.argv[1]
s = open(SRC, encoding="utf-8").read()
def rep1(old, new):
    global s
    assert s.count(old) == 1, "anchor not unique: " + old[:60]
    s = s.replace(old, new)
rep1('    std::string mode = "aiv";\n    bool quiet = false;\n',
     '    std::string mode = "aiv";\n    bool quiet = false;\n'
     '    std::string dump;   // VP-602: 逐元素 dump 路径\n')
rep1('        else if (s == "--quiet") a.quiet = true;\n',
     '        else if (s == "--quiet") a.quiet = true;\n'
     '        else if (s.rfind("--dump=", 0) == 0) a.dump = s.c_str() + 7;\n')
rep1('        const bool ok = (bad_sol == 0) && (bad_res == 0);\n',
     '        if (!a.dump.empty()) {\n'
     '            FILE* fp = std::fopen(a.dump.c_str(), "w");\n'
     '            if (fp) {\n'
     '                std::fprintf(fp, "# m=%u n=%u k=%u batch=%u seed=%llu\\n",\n'
     '                             a.m, a.n, a.k, a.batch, (unsigned long long)a.seed);\n'
     '                std::fprintf(fp, "# sPer=%zu rPer=%zu\\n", sPer, rPer);\n'
     '                for (size_t q = 0; q < Xf.size(); ++q)\n'
     '                    std::fprintf(fp, "sol[%zu] got=%a want=%a\\n", q, (double)Xf[q], Xgold[q]);\n'
     '                for (size_t q = 0; q < Xf.size(); ++q) {\n'
     '                    const double e = std::fabs((double)Xf[q] - Xgold[q]);\n'
     '                    const double l = ATOL + RTOL * std::fabs(Xgold[q]);\n'
     '                    std::fprintf(fp, "err[%zu] err=%.17g lim=%.17g ratio=%.17g\\n", q, e, l, e / l);\n'
     '                }\n'
     '                for (uint32_t bb = 0; bb < a.batch; ++bb)\n'
     '                    for (uint32_t cc = 0; cc < a.k; ++cc)\n'
     '                        std::fprintf(fp, "res[%u] got=%a want=%a\\n", bb * a.k + cc,\n'
     '                                     (double)Rf[(size_t)bb * rPer + cc], Rgold[(size_t)bb * rPer + cc]);\n'
     '                std::fclose(fp);\n'
     '                std::printf("[dump] %s (%zu sol)\\n", a.dump.c_str(), Xf.size());\n'
     '            }\n'
     '        }\n'
     '        const bool ok = (bad_sol == 0) && (bad_res == 0);\n')
open(SRC, "w", encoding="utf-8").write(s)
print("[patched]", SRC)
PY

source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
H="$D/h/local/cpu_sim"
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

build_one() { # name kernel-dir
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

build_one base "$BASE/op_kernel"    || exit 1
build_one b2   "$W/b2-code/op_kernel" || exit 1
build_one A    "$W/code/op_kernel"    || exit 1
build_one B    "$W/b-code/op_kernel"  || exit 1

run_one() { # name tag m n k batch cond
  local NAME=$1 TAG=$2 M=$3 N=$4 K=$5 BT=$6 CD=$7
  local OUT=$D/out/$NAME
  ( cd "$OUT" && ./app_cpu --m=$M --n=$N --k=$K --batch=$BT --cores=1 --cond=$CD --retries=1 \
      --dump=$D/out/dump/dump_${NAME}_${TAG}.txt ) 2>&1 | grep -Ev "TmSim|npuchk"
}

echo "===== [4] 仿真 + dump ====="
SHAPES=(
  "32 16 4 1 1e2   m32n16k4b1"
  "64 32 4 1 1e2   m64n32k4b1"
  "128 64 4 1 1e2  m128n64k4b1"
  "192 96 4 1 1e2  m192n96k4b1"
  "256 128 4 1 1e2 m256n128k4b1"
  "384 192 4 1 1e2 m384n192k4b1"
  "128 64 4 1 1e3  m128n64k4b1_cond1e3"
  "64 32 3 2 1e2   m64n32k3b2"
)
for spec in "${SHAPES[@]}"; do
  set -- $spec
  M=$1; N=$2; K=$3; BT=$4; CD=$5; TAG=$6
  echo "===== shape $TAG (m=$M n=$N k=$K batch=$BT cond=$CD) ====="
  for NAME in base b2 A B; do
    echo "--- $NAME ---"
    run_one $NAME "$TAG" $M $N $K $BT $CD
  done
done
echo "===== done ====="
