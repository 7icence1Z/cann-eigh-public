import sys; sys.path.insert(0,".")
import judge
from pathlib import Path
v = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants\_r2k")
bad = 0
for n in (256, 200, 64):
    for up in (0,1):
        for fam in ("random","cluster","tight","laplacian","scaled"):
            r,msg = judge.run_one(v, n, 1, up, fam, 12345, garbage=1e30)
            if r is None: print(f"  n={n} U={up} {fam}: 失败 {msg[:60]}"); bad+=1; continue
            w = r[0]
            flag = "PASS" if w['ok'] else "*** FAIL ***"
            if not w['ok']: bad += 1
            if not w['ok'] or fam in ("cluster","laplacian"):
                print(f"  n={n:>3} U={up} {fam:<10} λ坏={w['n_lam_bad']} orth={w['orth']:.2e} recon={w['rec']:.2e} {flag}")
print("失败组合:", bad)
