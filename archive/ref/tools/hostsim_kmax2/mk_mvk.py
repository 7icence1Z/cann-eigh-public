import shutil, sys
from pathlib import Path
sys.path.insert(0,".")
from bench import bench
import judge
base = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
src = base/"_mg8"
dst = base/"_mvk"
if dst.exists(): shutil.rmtree(dst)
shutil.copytree(src, dst)
p = dst/"linalg_eigh.cpp"
s = p.read_text(encoding="utf-8")
OLD = """        for (int64_t i = sub; i < act; i += nSub) {
            TwoFloat acc = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j) {
                // [w76] A 恒对称(逐位)：j>i 时读镜像元 A[j][i]，于是块内只需维护下三角
                const int64_t ia = (j <= i) ? i : j;
                const int64_t ja = (j <= i) ? j : i;
                acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + ia) * n + (beg + ja)), M1PV2(j)));
            }
            M1PU2_SET(i, tf_mul(acc, bta));
        }"""
NEW = """        for (int64_t i = sub; i < act; i += nSub) {
            // [w80] f32 乘积 + Kahan 补偿累加：每元素 ~5 个 f32 操作（原两-float 约 16 个）
            float sAcc = 0.0f, cAcc = 0.0f;
            for (int64_t j = 0; j < act; ++j) {
                // [w76] A 恒对称(逐位)：j>i 时读镜像元 A[j][i]，于是块内只需维护下三角
                const int64_t ia = (j <= i) ? i : j;
                const int64_t ja = (j <= i) ? j : i;
                const TwoFloat av = tf_get(t, AB + (beg + ia) * n + (beg + ja));
                const TwoFloat vv = M1PV2(j);
                const float prod  = av.hi * vv.hi;
                const float yv    = prod - cAcc;
                const float tv    = sAcc + yv;
                cAcc = (tv - sAcc) - yv;
                sAcc = tv;
            }
            M1PU2_SET(i, tf_mul(tf_add(tf_mk(sAcc), tf_mk(cAcc)), bta));
        }"""
assert OLD in s, "matvec 锚点未找到"
s = s.replace(OLD, NEW, 1)
p.write_text(s, encoding="utf-8")
print("建好 _mvk（matvec -> Kahan）")
t = {}
for n in (256, 200, 100, 64):
    t[n], ok, m, _ = bench(dst, n, 1, 0, reps=3)
print("耗时 ms:", {k: round(v*1000,1) for k,v in t.items()})
for n in (256, 200, 64):
    r, _ = judge.run_one(dst, n, 1, 0, "random", 12345, garbage=1e30)
    w = r[0]
    print(f"  n={n}: λ坏={w['n_lam_bad']} max|Δλ|={w['max_dW']:.2e} orth={w['orth']:.2e} recon={w['rec']:.2e} {'PASS' if w['ok'] else '*** FAIL ***'}")
