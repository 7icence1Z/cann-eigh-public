"""VP-618 J1/J2 (fixed): mutually-exclusive sections only; profile s against the
independent W17 air-gapped scalar-chain calibration t_step = 3.64 ns/step."""
import sys, math
sys.path.insert(0,'/tmp/vm3-VP-618-calc')
import numpy as np
from model import SHAPES, sections, T_V240, T_V603

KEYS=["c0","c1","c2","c3","c4","c5"]
EXCL=["S0_norm","S1_trA","S1b_scale","S2_trB","S3_qr","S4_solve","S5_res"]

def tot(sec, with_colscale=True):
    return dict(sc=sum(v["sc"] for k,v in sec.items() if k in EXCL),
                dma=sum(v["dma"] for k,v in sec.items() if k in EXCL),
                byts=sum(v["byts"] for k,v in sec.items() if k in EXCL))

def mk(scale_m=1, with_colscale=True):
    out=[]
    for c in KEYS:
        s=dict(SHAPES[c]); s["m"]=s["n"]*scale_m
        sec=sections(s, with_colscale, True)
        out.append((c, s, tot(sec, with_colscale), sec))
    return out

def prof(scale_m, with_colscale, t_fixed):
    rows=mk(scale_m, with_colscale)
    ys=np.array([T_V240[c] for c,_,_,_ in rows])
    sc=np.array([t["sc"] for _,_,t,_ in rows], float)
    best=None
    for sv in np.arange(1.0, 6.001, 0.005):
        pred = t_fixed + sv*1e-3*sc
        rel=(pred-ys)/ys
        rms=float(np.sqrt(np.mean(rel**2))); mx=float(np.max(np.abs(rel)))
        if best is None or rms<best[0]: best=(rms,sv,mx,pred,rel)
    return best

print("== calibration: scalar-step cost (profile, T_fixed as W13 early-exit floor 31.6us) ==")
for scale_m in (1,2):
    for cs in (False,True):
        rms,sv,mx,pred,rel = prof(scale_m,cs,31.6)
        print(f"  m={scale_m}n colscale={cs}: s={sv:.3f} ns/step  rms_rel={rms*100:5.2f}%  max_rel={mx*100:6.2f}%")

print("\n== chosen model: m=n, V228/V603 sections (V240 data is a subset) ==")
rms,sv,mx,pred,rel = prof(1,True,31.6)
rows=mk(1,True)
for (c,s,t,sec),p,y_,r in zip(rows,pred,[T_V240[c] for c in KEYS],rel):
    print(f"  {c}: sc={t['sc']:10d}  meas={y_:9.2f}  pred={p:9.2f}  rel={r*100:+6.2f}%")
print(f"  rms={rms*100:.2f}%  max={mx*100:.2f}%   s={sv:.3f} ns/step")

print("\n== per-case implied s_i = (time-31.6us)/sc  and vs 3.64 ns/step (W17) ==")
for c,s,t,sec in rows:
    si=(T_V240[c]-31.6)/t["sc"]*1e3
    print(f"  {c}: n={s['n']:3d} k={s['k']} b={s['b']}  sc={t['sc']:10d}  s_i={si:6.3f} ns/step  ratio_to_3.64={si/3.64:.2f}")

print("\n== J2 section breakdown (s=3.664 ns/step, = measured W17 chain rate) ==")
sv=3.664
for c in ["c0","c4","c1","c5","c2"]:
    s=dict(SHAPES[c]); sec=sections(s,True,True)
    t=tot(sec)
    base=T_V240[c]
    print(f"  -- {c}: n={s['n']} k={s['k']} b={s['b']}  time={base} us  sc_total={t['sc']}")
    parts=[]
    for name in EXCL:
        if name in sec:
            parts.append((name, sec[name]["sc"], sec[name]["sc"]*sv*1e-3, sec[name]["dma"]))
    if "S3_qr" in sec:
        parts.append(("S3_qr.dot3a(L269-271)", sec["S3a_Acols"]["sc"], sec["S3a_Acols"]["sc"]*sv*1e-3, sec["S3a_Acols"]["dma"]))
        parts.append(("S3_qr.dot3b(L292-294)", sec["S3b_Bcols"]["sc"], sec["S3b_Bcols"]["sc"]*sv*1e-3, sec["S3b_Bcols"]["dma"]))
        parts.append(("S3_qr.other(clear/norm/L233-260)", sec["S3_qr"]["sc"]-sec["S3a_Acols"]["sc"]-sec["S3b_Bcols"]["sc"],
                      (sec["S3_qr"]["sc"]-sec["S3a_Acols"]["sc"]-sec["S3b_Bcols"]["sc"])*sv*1e-3, 0))
    parts.sort(key=lambda x:-x[1])
    for name,sc_,us,dma in parts:
        print(f"     {name:32s} sc={int(sc_):11d}  dma={dma:8d}  t={us:10.2f} us  share={us/base*100:6.2f}%")

print("\n== J3 projection: skip AT0/BT0 duplicate transposes when m==n (L170,L216 conditional on mA>mN) ==")
for c in ["c0","c1","c2","c3","c4","c5"]:
    s=dict(SHAPES[c])
    a=sections(s,True,True); b=sections(s,True,False)
    saved_sc = tot(a)["sc"]-tot(b)["sc"]
    saved_dma= tot(a)["dma"]-tot(b)["dma"]
    d_us = saved_sc*sv*1e-3
    print(f"  {c}: saved sc={saved_sc:9d} ({d_us:7.2f} us)  saved dma={saved_dma:7d}  -> {d_us/T_V240[c]*100:5.2f}% of time")
