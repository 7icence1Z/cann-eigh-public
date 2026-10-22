#!/usr/bin/env bash
# VP-509 复现脚本（零额度：全部本地 CPU 功能仿真，不碰平台）
#   bash repro.sh 2>&1 | tee sim.log
# 依赖：ASCEND CANN 环境 + /home/wzh/go/cannjudge/lstsq 源码树；产物全落 /tmp/vm3-VP-509-*
# 说明：dump harness 是 cpu_sim_main.cpp 的 /tmp 副本（加 --dump= 开关），项目树只读。
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
LSTSQ=/home/wzh/go/cannjudge/lstsq
BV=/home/wzh/go/verimode3/tools/build_variant.sh
VP=VP-509
D=/tmp/vm3-VP-509-dump; mkdir -p "$D"
BASE=$LSTSQ/work/W20-V228-colscale-lastslot/code
REF=$D/ref/code                      # V228 去置 0 = 天然值参考基线（只落 /tmp）
TAGS="ref s050 s090 s110 s200"

echo "########## 0) 底座 / 参考基线 / 变体指纹 ##########"
rm -rf "$D/ref"; mkdir -p "$D/ref"
cp -r "$BASE" "$REF"
python3 - "$REF/op_kernel/linalg_lstsq.cpp" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1]); t = p.read_text(encoding="utf-8")
old = "            ubSol.SetValue(mN * mK - 1u, 0.0f);\n"
assert t.count(old) == 1
p.write_text(t.replace(old, "            // VP-509 ref: 去置 0，保留天然值（仅 /tmp 参考基线）\n", 1), encoding="utf-8")
PY
md5sum "$BASE/op_kernel/linalg_lstsq.cpp" "$REF/op_kernel/linalg_lstsq.cpp" \
      "$LSTSQ"/work/W23-V509-*/code/op_kernel/linalg_lstsq.cpp
echo "--- diff V228 -> ref（应只删 1 行置 0）---"
diff -u "$BASE/op_kernel/linalg_lstsq.cpp" "$REF/op_kernel/linalg_lstsq.cpp"

echo; echo "########## 1) dump harness（/tmp 副本 + --dump= 开关） ##########"
if [ ! -f "$D/dump_main.cpp" ]; then
  cp "$LSTSQ/local/cpu_sim/cpu_sim_main.cpp" "$D/dump_main.cpp"
  python3 - "$D/dump_main.cpp" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1]); t = p.read_text(encoding="utf-8")
t = t.replace('    bool quiet = false;\n', '    bool quiet = false;\n    std::string dump;\n', 1)
t = t.replace('        else if (s == "--quiet") a.quiet = true;\n',
              '        else if (s == "--quiet") a.quiet = true;\n        else if (s.rfind("--dump=", 0) == 0) a.dump = s.c_str() + 7;\n', 1)
old = '        std::memcpy(Rf.data(), rGM, Rf.size() * sizeof(float));\n'
blk = old + '''        if (!a.dump.empty()) {
            if (FILE* f = std::fopen((a.dump + ".sol.bin").c_str(), "wb")) { std::fwrite(Xf.data(), sizeof(float), Xf.size(), f); std::fclose(f); }
            if (FILE* f = std::fopen((a.dump + ".res.bin").c_str(), "wb")) { std::fwrite(Rf.data(), sizeof(float), Rf.size(), f); std::fclose(f); }
            if (FILE* f = std::fopen((a.dump + ".gold.bin").c_str(), "wb")) { std::vector<float> G(Xgold.begin(), Xgold.end()); std::fwrite(G.data(), sizeof(float), G.size(), f); std::fclose(f); }
            std::printf("[dump] sol=%zu res=%zu -> %s.{sol,res,gold}.bin\\n", Xf.size(), Rf.size(), a.dump.c_str());
        }
'''
t = t.replace(old, blk, 1); p.write_text(t, encoding="utf-8"); print("[patch] dump_main.cpp ready")
PY
fi

cat > "$D/mk_dump.sh" <<'MK'
set -uo pipefail
VDIR="$1"; TAG="$2"; OUT="/tmp/vm3-VP-509-$TAG"; mkdir -p "$OUT"
LSTSQ_CPU_SIM_OUT="$OUT" VM3_VP=VP-509 bash /home/wzh/go/verimode3/tools/build_variant.sh "$VDIR" VP-509 --build-only || exit $?
sed -e 's#"\$HERE/cpu_sim_main.cpp"#"/tmp/vm3-VP-509-dump/dump_main.cpp"#' -e 's#app_cpu#app_dump#g' \
    /tmp/vm3-VP-509-build.sh > "/tmp/vm3-VP-509-dump/build_$TAG.sh"
LSTSQ_CPU_SIM_OUT="$OUT" VM3_VP=VP-509 bash "/tmp/vm3-VP-509-dump/build_$TAG.sh" --build-only || exit $?
MK

echo; echo "########## 2) 编译（标准入口 build_variant.sh --build-only，rc 必须 0） ##########"
for t in $TAGS; do
  case $t in
    ref)  dir="$REF" ;;
    *)    dir="$LSTSQ/work/W23-V509-$t/code" ;;
  esac
  echo "--- [$t] $dir"
  if bash "$D/mk_dump.sh" "$dir" "$t" >/tmp/vm3-VP-509-compile-$t.log 2>&1; then
    echo "[compile-ok] $t rc=0"
  else
    echo "[compile-FAIL] $t"; tail -20 /tmp/vm3-VP-509-compile-$t.log
  fi
done

echo; echo "########## 3) 仿真 + dump（A: m=128 n=64 k=4 b=1；B: m=64 n=32 k=4 b=1） ##########"
ulimit -f $((256*1024)) 2>/dev/null; trap '' XFSZ
for shape in "A --m=128 --n=64 --k=4 --batch=1" "B --m=64 --n=32 --k=4 --batch=1"; do
  sh="${shape%% *}"; args="${shape#* }"
  for t in $TAGS; do
    echo "--- shape=$sh tag=$t ($args --cores=1)"
    ( cd "/tmp/vm3-VP-509-$t" && ./app_dump $args --cores=1 --quiet --retries=1 --dump="$D/sol${sh}_$t" 2>&1 | grep -v TmSim | grep "\[cfg\]\|\[dump\]\|\[result\]\|\[summary\]" )
    rm -rf "/tmp/vm3-VP-509-$t/npuchk"
  done
done

echo; echo "########## 4) bit 级断言（参考基线 ref = V228 去置 0；系数按 float32 舍入） ##########"
# 单一真相源：evidence/verify_bits.py（读 /tmp 下 dump，断言 (1) 只有 nk-1 变 (2) nk-1 bit 精确 (3) res 只变 c=k-1）
python3 "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/verify_bits.py"; echo "[verify_bits rc=$?]"

echo "########## 5) 完成 ##########"
