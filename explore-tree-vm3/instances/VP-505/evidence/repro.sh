#!/usr/bin/env bash
# VP-505 复现脚本（零额度：全部本地 CPU 仿真，不碰平台）
#   bash repro.sh 2>&1 | tee sim.log
# 依赖：ASCEND CANN 环境 + /home/wzh/go/cannjudge/lstsq 源码树；产物全落 /tmp/vm3-VP-505-*
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
LSTSQ=/home/wzh/go/cannjudge/lstsq
WRK=/home/wzh/go/verimode3/tools/build_variant.sh
D=/tmp/vm3-VP-505-dump; mkdir -p "$D"
BASE=$LSTSQ/work/W20-V228-colscale-lastslot/code
HALF=$LSTSQ/work/W23-V505-probe-half/code
DBL=$LSTSQ/work/W23-V505-probe-double/code

echo "########## 0) 底座与变体指纹 ##########"
md5sum "$BASE/op_kernel/linalg_lstsq.cpp" "$HALF/op_kernel/linalg_lstsq.cpp" "$DBL/op_kernel/linalg_lstsq.cpp"
echo "--- diff V228 -> half ---"; diff -u "$BASE/op_kernel/linalg_lstsq.cpp" "$HALF/op_kernel/linalg_lstsq.cpp"
echo "--- diff V228 -> double ---"; diff -u "$BASE/op_kernel/linalg_lstsq.cpp" "$DBL/op_kernel/linalg_lstsq.cpp"
echo "--- diff -rq 整树 ---"; diff -rq "$BASE/.." "$HALF/.."; diff -rq "$BASE/.." "$DBL/.."

echo; echo "########## 1) dump harness（不改项目树：main 拷贝到 /tmp 后打 --dump 补丁） ##########"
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
            std::printf("[dump] sol=%zu res=%zu -> %s.{sol,res}.bin\\n", Xf.size(), Rf.size(), a.dump.c_str());
        }
'''
t = t.replace(old, blk, 1); p.write_text(t, encoding="utf-8"); print("[patch] dump_main.cpp ready")
PY
fi
cat > "$D/mk_dump.sh" <<'MK'
set -uo pipefail
VDIR="$1"; TAG="$2"; OUT="/tmp/vm3-VP-505-$TAG"; mkdir -p "$OUT"
LSTSQ_CPU_SIM_OUT="$OUT" VM3_VP=VP-505 bash /home/wzh/go/verimode3/tools/build_variant.sh "$VDIR" VP-505 --build-only || exit $?
sed -e 's#"\$HERE/cpu_sim_main.cpp"#"/tmp/vm3-VP-505-dump/dump_main.cpp"#' -e 's#app_cpu#app_dump#g' \
    /tmp/vm3-VP-505-build.sh > "/tmp/vm3-VP-505-dump/build_$TAG.sh"
LSTSQ_CPU_SIM_OUT="$OUT" VM3_VP=VP-505 bash "/tmp/vm3-VP-505-dump/build_$TAG.sh" --build-only || exit $?
MK

echo; echo "########## 2) 编译（标准入口 build_variant.sh --build-only，rc 必须 0） ##########"
for t in v228:"$BASE" half:"$HALF" double:"$DBL"; do
  tag="${t%%:*}"; dir="${t#*:}"
  echo "--- [$tag] $dir"
  bash "$D/mk_dump.sh" "$dir" "$tag" && echo "[compile-ok] $tag rc=0" || echo "[compile-FAIL] $tag"
done

echo; echo "########## 3) 仿真 + dump（A: m=128 n=64 k=4 batch=1；B: m=64 n=32 k=3 batch=2） ##########"
ulimit -f $((256*1024)) 2>/dev/null; trap '' XFSZ
for shape in "A --m=128 --n=64 --k=4 --batch=1" "B --m=64 --n=32 --k=3 --batch=2"; do
  sh="${shape%% *}"; args="${shape#* }"
  for tag in v228 half double; do
    echo "--- shape=$sh tag=$tag ($args --cores=1)"
    ( cd "/tmp/vm3-VP-505-$tag" && ./app_dump $args --cores=1 --quiet --retries=1 --dump="$D/sol${sh}_$tag" 2>&1 | grep -v TmSim | grep "\[cfg\]\|\[dump\]\|\[result\]" )
    rm -rf "/tmp/vm3-VP-505-$tag/npuchk"
  done
done

echo; echo "########## 4) 逐元素比对（solution 只差 nk-1；residual 只差 c=k-1） ##########"
python3 - <<'PY'
import struct, pathlib
def load(p):
    b = pathlib.Path(p).read_bytes(); return list(struct.unpack("<%df" % (len(b)//4), b))
for shape, n, k, batch in (("A", 64, 4, 1), ("B", 32, 3, 2)):
    idx = n * k * batch - 1
    s = {t: load(f"/tmp/vm3-VP-505-dump/sol{shape}_{t}.sol.bin") for t in ("v228", "half", "double")}
    r = {t: load(f"/tmp/vm3-VP-505-dump/sol{shape}_{t}.res.bin") for t in ("v228", "half", "double")}
    print(f"=== shape {shape}: n={n} k={k} batch={batch} len(sol)={len(s['v228'])} nk-1(idx overall)={idx}")
    for a, b in (("v228", "half"), ("v228", "double"), ("half", "double")):
        d = [i for i in range(len(s[a])) if s[a][i] != s[b][i]]
        print(f"  sol {a:6s} vs {b:6s}: 逐位不同 idx={d}  (相同 {len(s[a])-len(d)}/{len(s[a])})")
        for i in d:
            print(f"      idx={i}: {a}={s[a][i]!r}  {b}={s[b][i]!r}  ratio={s[b][i]/s[a][i] if s[a][i] else float('nan')!r}")
        dr = [i for i in range(len(r[a])) if r[a][i] != r[b][i]]
        print(f"  res {a:6s} vs {b:6s}: 不同 idx={dr}（期望 [{batch*k-1}] = 最后 batch 的 c=k-1）")
    print(f"  P2/P1 at nk-1 = {s['double'][idx]/s['half'][idx]!r}  (期望 4.0)")
PY

echo; echo "########## 5) 原值对照（local-only：去掉置零即得天然值，仅存 /tmp，不进项目树） ##########"
rm -rf /tmp/vm3-VP-505-natural && mkdir -p /tmp/vm3-VP-505-natural
cp -r "$BASE" /tmp/vm3-VP-505-natural/code
python3 - <<'PY'
import pathlib
p = pathlib.Path("/tmp/vm3-VP-505-natural/code/op_kernel/linalg_lstsq.cpp")
t = p.read_text(encoding="utf-8"); old = "            ubSol.SetValue(mN * mK - 1u, 0.0f);\n"
assert t.count(old) == 1
p.write_text(t.replace(old, "            // VP-505 local-only: 不置零，保留天然值 nk-1\n", 1), encoding="utf-8")
PY
echo "--- diff V228 -> natural(local-only) ---"
diff -u "$BASE/op_kernel/linalg_lstsq.cpp" /tmp/vm3-VP-505-natural/code/op_kernel/linalg_lstsq.cpp
bash "$D/mk_dump.sh" /tmp/vm3-VP-505-natural/code natural && echo "[compile-ok] natural rc=0"
for shape in "A --m=128 --n=64 --k=4 --batch=1" "B --m=64 --n=32 --k=3 --batch=2"; do
  sh="${shape%% *}"; args="${shape#* }"
  echo "--- shape=$sh tag=natural ($args --cores=1)"
  ( cd /tmp/vm3-VP-505-natural && ./app_dump $args --cores=1 --quiet --retries=1 --dump="$D/sol${sh}_natural" 2>&1 | grep -v TmSim | grep "\[result\]\|\[dump\]" )
  rm -rf /tmp/vm3-VP-505-natural/npuchk
done
echo "--- 天然值 vs P1/P2（要求 bit 精确 ==0.5x / ==2x） ---"
python3 - <<'PY'
import struct, pathlib
def load(p):
    b = pathlib.Path(p).read_bytes(); return list(struct.unpack("<%df" % (len(b)//4), b))
for shape, n, k, batch in (("A", 64, 4, 1), ("B", 32, 3, 2)):
    idx = n * k * batch - 1
    nat = load(f"/tmp/vm3-VP-505-dump/sol{shape}_natural.sol.bin")
    half = load(f"/tmp/vm3-VP-505-dump/sol{shape}_half.sol.bin")
    dbl = load(f"/tmp/vm3-VP-505-dump/sol{shape}_double.sol.bin")
    print(f"=== shape {shape} nk-1 idx={idx}: 原值 o={nat[idx]!r}")
    print(f"    P1={half[idx]!r}  0.5*o={0.5*nat[idx]!r}  bit-equal={half[idx]==0.5*nat[idx]}")
    print(f"    P2={dbl[idx]!r}  2.0*o={2.0*nat[idx]!r}  bit-equal={dbl[idx]==2.0*nat[idx]}")
    print(f"    除 idx={idx} 外 natural vs P1 逐位一致={all(nat[i]==half[i] for i in range(len(nat)) if i!=idx)}; "
          f"vs P2={all(nat[i]==dbl[i] for i in range(len(nat)) if i!=idx)}")
PY
