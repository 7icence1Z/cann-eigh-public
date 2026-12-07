import shutil, sys
from pathlib import Path
sys.path.insert(0,".")
from bench import bench
import judge
base = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
src = base/"_uv"
OLD = "gtile != nullptr && gacc != nullptr && k > 0 && n == rootN"
print(f"{'阈值':>5} | {'n256 ms':>8} {'n200 ms':>8} | {'256:λ坏':>7} {'orth':>9} {'recon':>9} | {'64:λ坏':>6} {'orth':>9} | 判定")
for vmin in (0, 64, 128, 160, 192):
    tag = f"_mg{vmin}"
    dst = base/tag
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst)
    p = dst/"linalg_eigh.cpp"
    s = p.read_text(encoding="utf-8")
    assert s.count(OLD) == 2, f"锚点数量 {s.count(OLD)}"
    new = f"gtile != nullptr && gacc != nullptr && k > 0 && n >= {vmin}" if vmin else OLD
    s = s.replace(OLD, new)
    p.write_text(s, encoding="utf-8")
    t256, ok1, m1, _ = bench(dst, 256, 1, 0, reps=3)
    t200, ok2, m2, _ = bench(dst, 200, 1, 0, reps=3)
    r256, _ = judge.run_one(dst, 256, 1, 0, "random", 12345, garbage=1e30)
    r64, _  = judge.run_one(dst, 64, 1, 0, "random", 12345, garbage=1e30)
    if not ok1 or not ok2 or r256 is None or r64 is None:
        print(f"{vmin:>5} | 失败 {str(m1 or m2)[:60]}"); continue
    w, w6 = r256[0], r64[0]
    okall = w['ok'] and w6['ok']
    print(f"{vmin:>5} | {t256*1000:>8.1f} {t200*1000:>8.1f} | {w['n_lam_bad']:>7} {w['orth']:>9.2e} {w['rec']:>9.2e} | {w6['n_lam_bad']:>6} {w6['orth']:>9.2e} | {'PASS' if okall else '*** FAIL ***'}")
