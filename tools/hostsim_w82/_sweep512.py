import sys
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge
from pathlib import Path

v = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants\w82-gm512")
fams = ["random", "cluster", "tight", "laplacian", "scaled"]

print("== n sweep (uplo=0, seed=12345) ==")
print(f"{'n':>4} " + " ".join(f"{f[:9]:>10}" for f in fams))
worst_all = 0
for n in [257, 260, 300, 320, 384, 400, 450, 500, 511, 512]:
    row = []
    for fam in fams:
        res, msg = judge.run_one(v, n, 1, 0, fam, 12345)
        if res is None:
            row.append("ERR"); continue
        r = res[0]
        worst_all = max(worst_all, r["max_dW"])
        row.append("ok" if r["ok"] else f"BAD({r['max_dW']:.1e})")
    print(f"{n:>4} " + " ".join(f"{c:>10}" for c in row))
print("worst max_dW over sweep:", f"{worst_all:.2e}")

print()
print("== cluster multi-seed (uplo=0) ==")
seeds = [1, 2, 3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 12345, 99999, 424242]
print(f"{'n':>4} " + " ".join(f"{s:>7}" for s in seeds))
for n in [257, 300, 450, 512]:
    row = []
    for s in seeds:
        res, msg = judge.run_one(v, n, 1, 0, "cluster", s)
        row.append("ERR" if res is None else ("ok" if res[0]["ok"] else f"{res[0]['max_dW']:.0e}"))
    print(f"{n:>4} " + " ".join(f"{c:>7}" for c in row))
