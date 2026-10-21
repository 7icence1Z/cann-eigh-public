#!/usr/bin/env python3
"""VP-618 J1/J2: lstsq (V228+V603 Axpy) per-case time -> per-section cost inversion.

Data:
  A) 6ad6044e193e507d8e26b912 = W21-V240-vecaxpy, 12 per-case time (complete), same Axpy
     kernel family as VP-603 (but no column-scaling sections 0/1b).
  B) 6ad716f3193e507d8eb017e9 = W24-V603-vecaxpy (the submission J1 names). Only 3 values
     are locally recorded (c0/c1/c2 = 193/3893/179156 us); the 12-row detail was never
     backfilled into trial-ledger.jsonl nor cannjudge-bot/_mine. Used for cross-check on
     the column-scaling delta.
"""
import math
import numpy as np

R = 8
def au8(x): return (x + 7) & ~7

SHAPES = {
    "c0":  dict(m=16,  n=16,  k=1, b=4),
    "c1":  dict(m=64,  n=64,  k=2, b=4),
    "c2":  dict(m=256, n=256, k=3, b=4),
    "c3":  dict(m=15,  n=15,  k=1, b=3),
    "c4":  dict(m=50,  n=50,  k=2, b=3),
    "c5":  dict(m=200, n=200, k=3, b=4),
}
for _a,_b in [("c0","c6"),("c1","c7"),("c2","c8"),("c3","c9"),("c4","c10"),("c5","c11")]:
    SHAPES[_b] = SHAPES[_a]
PR_DENOM  = {"c0": 64, "c1": 512, "c2": 3072, "c3": 45, "c4": 300, "c5": 2400}
WORK_PROBE= {"c0": 512, "c1": 18800, "c2": 295000, "c3": 512, "c4": 8200, "c5": 131000}
T_V240 = {
    "c0": 177.72, "c1": 3696.36, "c2": 178899.87, "c3": 162.92,
    "c4": 2098.21, "c5": 91371.87,
    "c6": 175.26, "c7": 3687.09, "c8": 178879.32, "c9": 162.29,
    "c10": 2106.53, "c11": 91276.57,
}
T_V603 = {"c0": 193.0, "c1": 3893.0, "c2": 179156.0}
FLOOR_US = 31.6

def sections(s, with_colscale=True, with_at0=True):
    m, n, k, b = s["m"], s["n"], s["k"], s["b"]
    nb = math.ceil(m / R)
    sec = {}
    if with_colscale:
        sec["S0_norm"] = dict(sc=3*m*n*b, dma=nb*b, vec=0, byts=m*n*4*b)
    at0 = 2 if with_at0 else 1
    sec["S1_trA"] = dict(sc=2*m*n*b, dma=nb*n*b*at0, vec=0, byts=2*m*n*4*b)
    if with_colscale:
        sec["S1b_scale"] = dict(sc=2*m*n*b, dma=2*n*b, vec=0, byts=2*m*n*4*b)
    sec["S2_trB"] = dict(sc=2*m*k*b, dma=nb*k*b*at0, vec=0, byts=2*m*k*4*b)
    sum_mj = n*m - n*(n-1)//2
    sc_clear = m*n
    sc_ss = 2*sum_mj
    sc_vtv = 2*(sum_mj - n)
    sc_norm = 2*(sum_mj - n)
    dot_elems = 0
    for j in range(n):
        dot_elems += (n - j - 1)*(m - j) + k*(m - j)
    sc_dot = 2*dot_elems
    sc_qr = sc_clear + sc_ss + sc_vtv + sc_norm + sc_dot
    n_upd = n*(n-1)//2 + n*k
    dma_qr = (2*n + 2*n_upd)*b
    sec["S3_qr"] = dict(sc=sc_qr*b, dma=dma_qr, vec=n_upd*m*b,
                        byts=2*n*m*4*b + 2*n_upd*m*4*b)
    dot3a = sum((n-j-1)*(m-j) for j in range(n))
    dot3b = k*sum_mj
    sec["S3a_Acols"] = dict(sc=2*dot3a*b, dma=2*(n*(n-1)//2)*b,
                            vec=(n*(n-1)//2)*m*b, byts=2*(n*(n-1)//2)*m*4*b)
    sec["S3b_Bcols"] = dict(sc=2*dot3b*b, dma=2*(n*k)*b,
                            vec=(n*k)*m*b, byts=2*(n*k)*m*4*b)
    sec["S4_solve"] = dict(sc=k*n*(n-1)//2*b, dma=k*(1+n)*b, vec=0,
                           byts=k*(1+n)*m*4*b)
    if m > n:
        sec["S5_res"] = dict(sc=k*n*(m-n)*b, dma=k*(n+1)*b, vec=0,
                             byts=k*(n+1)*m*4*b)
    return sec

def design(secs, keys=("sc", "dma", "vec")):
    return [sum(v[k] for v in secs.values()) for k in keys]

def fit(ids, times, with_colscale, with_at0=True, vecfree=False):
    rows, ys = [], []
    for cid in ids:
        secs = sections(SHAPES[cid], with_colscale, with_at0)
        rows.append([1.0] + design(secs))
        ys.append(times[cid])
    A = np.array(rows); y = np.array(ys)
    if not vecfree:
        A = A[:, :3]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    rel = (pred - y)/y
    return coef, pred, rel

if __name__ == "__main__":
    print("== shape consistency (pr denominator / work probe) ==")
    for cid, s in [(k,SHAPES[k]) for k in ["c0","c1","c2","c3","c4","c5"]]:
        nk = s["n"]*s["k"]*s["b"]; work = s["m"]*s["n"]*s["b"]
        print(f"  {cid}: n*k*b={nk:5d} (expect {PR_DENOM[cid]:5d})  m*n*b={work:7d} (probe {WORK_PROBE[cid]:7d})")

    keys6 = ["c0","c1","c2","c3","c4","c5"]
    keys12 = list(T_V240.keys())
    grp = {"c0":[175.26,177.72],"c1":[3687.09,3696.36],"c2":[178879.32,178899.87],
           "c3":[162.29,162.92],"c4":[2098.21,2106.53],"c5":[91276.57,91371.87]}

    print("\n== log-log scaling (6 scale groups, mean of duplicated pair) ==")
    xs = np.array([SHAPES[c]["n"]*SHAPES[c]["k"]*SHAPES[c]["b"] for c in keys6], float)
    ys = np.array([np.mean(grp[c]) for c in keys6])
    a_big = np.polyfit(np.log(xs[2:]), np.log(ys[2:]), 1)
    a_all = np.polyfit(np.log(xs), np.log(ys), 1)
    print(f"  nk>=300: slope={a_big[0]:.3f} icpt={a_big[1]:.3f}   all 6: slope={a_all[0]:.3f} icpt={a_all[1]:.3f}")
    for c in keys6:
        print(f"  {c}: nk={int(xs[keys6.index(c)]):5d}  time={np.mean(grp[c]):9.2f} us")

    print("\n== J1 fit on 6ad6044e (V240: Axpy, NO column scaling), 12 cases ==")
    coef, pred, rel = fit(keys12, T_V240, False)
    print(f"  T0={coef[0]:.2f} us  scalar={coef[1]:.3f} ns/step  dma={coef[2]:.3f} ns/call")
    for cid,p,y_,r in zip(keys12,pred,[T_V240[c] for c in keys12],rel):
        print(f"    {cid:4s} meas={y_:10.2f} pred={p:10.2f} rel={r*100:+6.2f}%")

    print("\n== J1 fit, V228/V603 shape (adds S0+S1b), same time set ==")
    coef2, pred2, rel2 = fit(keys12, T_V240, True)
    print(f"  T0={coef2[0]:.2f} us  scalar={coef2[1]:.3f} ns/step  dma={coef2[2]:.3f} ns/call")
    for cid,p,y_,r in zip(keys12,pred2,[T_V240[c] for c in keys12],rel2):
        print(f"    {cid:4s} meas={y_:10.2f} pred={p:10.2f} rel={r*100:+6.2f}%")

    print("\n== cross-check: predicted S0+S1b delta vs measured V603-V240 ==")
    for cid in ["c0","c1","c2"]:
        sf = sections(SHAPES[cid], True); sb = sections(SHAPES[cid], False)
        d_sc  = sum(sf[k]["sc"] for k in ("S0_norm","S1b_scale"))
        d_dma = sum(sf[k]["dma"] for k in ("S0_norm","S1b_scale"))
        delta = d_sc*coef2[1]*1e-3 + d_dma*coef2[2]*1e-3
        print(f"  {cid}: predicted={delta:8.2f} us  measured={T_V603[cid]-T_V240[cid]:8.2f} us")
