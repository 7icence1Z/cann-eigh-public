import sys, time; sys.path.insert(0,".")
import judge, numpy as np
from pathlib import Path
v80 = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants\w80-par")
v77 = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants\w77-safe-v2")
print("场景：hostsim 报告 blkNum=blocks，但实际只有一个核 ⇒ 屏障必然探测失败")
print(f"{'变体':<10} {'n':>4} {'b':>2} {'blocks':>6} | {'耗时':>8} {'λ坏':>4} {'orth':>9}  判定")
for v,name in ((v77,'w77'),(v80,'w80-par')):
    for n,b,blk in ((200,1,40),(100,8,40)):
        t0=time.time()
        res,msg = judge.run_one(v,n,b,0,"random",12345,garbage=1e30)
        dt=time.time()-t0
        if res is None: print(f"{name:<10} {n:>4} {b:>2} {blk:>6} | 失败 {msg[:60]}"); continue
        w=max(res,key=lambda r:(r['n_lam_bad'],r['orth']))
        print(f"{name:<10} {n:>4} {b:>2} {blk:>6} | {dt:>7.3f}s {w['n_lam_bad']:>4} {w['orth']:>9.2e}  {'PASS' if w['ok'] else '*** FAIL ***'}")
