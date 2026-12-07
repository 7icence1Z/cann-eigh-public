import shutil, sys
from pathlib import Path
sys.path.insert(0,".")
from bench import bench
import judge
base = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
src = base/"_uv"
OLD = "gtile != nullptr && gacc != nullptr && k > 0 && n == rootN"
print(f"{'阈值':>5} | {'n256 ms':>8} {'n200 ms':>8} {'n100 ms':>8} | {'256 orth':>9} {'256 recon':>10} {'256 λ坏':>7} {'200 λ坏':>7} {'64 λ坏':>6} | 判定")
for vmin in (2, 8, 16, 24, 32, 48, 64):
    tag = f"_mg{vmin}"
    dst = base/tag
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(src, dst)
    p = dst/"linalg_eigh.cpp"
    s = p.read_text(encoding="utf-8")
    s = s.replace(OLD, f"gtile != nullptr && gacc != nullptr && k > 0 && n >= {vmin}")
    p.write_text(s, encoding="utf-8")
    t = {}
    for n in (256, 200, 100):
        t[n], ok, m, _ = bench(dst, n, 1, 0, reps=3)
    rs = {}
    okall = True
    for n in (256, 200, 64):
        r, _ = judge.run_one(dst, n, 1, 0, "random", 12345, garbage=1e30)
        rs[n] = r[0] if r else None
        okall = okall and rs[n] is not None and rs[n]['ok']
    w = rs[256]
    if w is None: print(f"{vmin:>5} | 失败"); continue
    print(f"{vmin:>5} | {t[256]*1000:>8.1f} {t[200]*1000:>8.1f} {t[100]*1000:>8.1f} | "
          f"{w['orth']:>9.2e} {w['rec']:>10.2e} {w['n_lam_bad']:>7} {rs[200]['n_lam_bad']:>7} {rs[64]['n_lam_bad']:>6} | "
          f"{'PASS' if okall else '*** FAIL ***'}")
