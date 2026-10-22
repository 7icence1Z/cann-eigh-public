import numpy as np, time
from lstsq_impl import *
rng=np.random.default_rng(123)
# 1) tsum vs 逐元素
def ts_ref(vals):
    s=np.float32(0); c=np.float32(0)
    for x in vals:
        t=np.float32(s+x); bb=np.float32(t-s)
        c=np.float32(c+(np.float32(s-np.float32(t-bb))+np.float32(x-bb))); s=t
    return t[-1] if False else s,c
bad=0
for trial in range(200):
    n=rng.integers(1,200)
    scale=10.0**rng.uniform(-8,4)
    x=(rng.standard_normal(n)*scale).astype(np.float32)
    a=tsum_add_reduce(x); b=ts_ref(x)
    if a!=b: bad+=1; print("MISMATCH",trial,a,b)
print("tsum bitwise mismatches:",bad,"/200")
# 2) ours cumsum vs 逐元素 ref
for (m,n,k) in [(10,6,2),(16,9,3)]:
    A=rng.standard_normal((m,n)); B=rng.standard_normal((m,k))
    o=ours_lstsq(A,B)[0]; r=ours_lstsq_ref(A,B)
    print(f"ours vs ref bitwise m={m} n={n} k={k}: equal={np.array_equal(o,r)} maxdiff={np.abs(o-r).max():.3e}")
# 3) ours vs f64 SVD
for (m,n,k) in [(10,6,2),(64,32,8)]:
    A=rng.standard_normal((m,n)); B=rng.standard_normal((m,k))
    o=ours_lstsq(A,B)[0]; g=g1_dgelss(A,B)
    d=np.abs(o-g); rel=d/(1e-4+1e-4*np.abs(g))
    print(f"ours vs G1 m={m} n={n}: max|d|={d.max():.3e} max_rel(x/(1e-4+1e-4|g|))={rel.max():.3f} match_frac={(rel<=1).mean():.3f}")
# 4) 候选们在良态随机小问题上彼此差多少
A=rng.standard_normal((60,30)); B=rng.standard_normal((60,4))
xs={name:f(A,B) for name,f in CANDIDATES.items()}
xs["OURS"]=ours_lstsq(A,B)[0]
for n1 in xs:
    print(n1, " ".join(f"{np.abs(xs[n1]-xs[n2]).max():.1e}" for n2 in xs))
print("keys:",list(xs))
# 5) timing on 3072 shape single batch
A=rng.standard_normal((512,256)); B=rng.standard_normal((512,4))
t0=time.time(); o=ours_lstsq(A,B)[0]; t1=time.time(); g=g3_naive_qr(A,B); t2=time.time()
print(f"timing ours={t1-t0:.2f}s g3={t2-t1:.2f}s ; ours-vs-g3 max|d|={np.abs(o-g).max():.3e}")
