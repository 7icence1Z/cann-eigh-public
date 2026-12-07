import shutil, sys
from pathlib import Path
sys.path.insert(0,".")
from bench import bench
import judge
base = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
dst = base/"_r2k"
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(base/"_mvk", dst)
p = dst/"linalg_eigh.cpp"
s = p.read_text(encoding="utf-8")
OLD = """                const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                const TwoFloat vj  = M1PV2(j);
                const TwoFloat uj  = M1PU2(j);
                const TwoFloat d   = tf_add(tf_mul(ui, vj), tf_mul(vi, uj));
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, d));"""
NEW = """                const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                const TwoFloat vj  = M1PV2(j);
                const TwoFloat uj  = M1PU2(j);
                // [w80] 增量只用 f32 hi 平面算（误差 ~eps·|d|），再以两-float 减法扣除
                const float dh = ui.hi * vj.hi + vi.hi * uj.hi;
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_mk(dh)));"""
assert OLD in s, "rank-2 锚点未找到"
s = s.replace(OLD, NEW, 1)
p.write_text(s, encoding="utf-8")
print("建好 _r2k")
t = {}
for n in (256, 200, 100, 64):
    t[n], ok, m, _ = bench(dst, n, 1, 0, reps=3)
print("耗时 ms:", {k: round(v*1000,1) for k,v in t.items()})
for n in (256, 200, 64):
    r, _ = judge.run_one(dst, n, 1, 0, "random", 12345, garbage=1e30)
    w = r[0]
    print(f"  n={n}: λ坏={w['n_lam_bad']} max|Δλ|={w['max_dW']:.2e} orth={w['orth']:.2e} recon={w['rec']:.2e} {'PASS' if w['ok'] else '*** FAIL ***'}")
