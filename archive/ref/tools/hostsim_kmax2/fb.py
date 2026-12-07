import sys, time, os, tempfile; sys.path.insert(0,".")
import run as R, numpy as np
from pathlib import Path
tmp=Path(tempfile.gettempdir())
v80=Path(r"D:\cann2026\cann-eigh-w27\eigh\variants\w80-par")
v77=Path(r"D:\cann2026\cann-eigh-w27\eigh\variants\w77-safe-v2")
n=200; b=1
rng=np.random.default_rng(12345); B=rng.standard_normal((n,n)); Ai=(B+B.T).astype(np.float32)
Ai.tofile(tmp/'fb.bin'); os.environ['EIGH_MATRIX_FILE']=str(tmp/'fb.bin')
Wr=np.linalg.eigvalsh((np.tril(Ai)+np.tril(Ai,-1).T).astype(np.float64))
print(f"{'变体':<8} {'blocks':>6} | {'耗时':>9} {'λ坏':>4} {'max|Δλ|':>10}  说明")
for v,name in ((v77,'w77'),(v80,'w80-par'),(v80,'w80-par')):
    blk = 40 if name=='w80-par' else 1
    t0=time.time()
    ok,msg=R.build_and_run(v,n,b,0,9,0,tmp/'fbo.bin',blocks=blk)
    dt=time.time()-t0
    if not ok: print(f"{name:<8} {blk:>6} | 失败 {msg[:70]}"); continue
    n2,bb,A,W,V=R.load_out(tmp/'fbo.bin')
    dW=np.abs(W.reshape(n)-Wr); bad=int((dW>1e-4+1e-4*np.abs(Wr)).sum())
    print(f"{name:<8} {blk:>6} | {dt:>8.3f}s {bad:>4} {dW.max():>10.2e}  {'探测失败->串行(预期)' if blk==40 else '基线'}")
