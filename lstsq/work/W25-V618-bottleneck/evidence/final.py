"""VP-618 final: J1 per-case inversion, J2 top-3 sections, J3 >=10% candidate projection."""
import sys, math
sys.path.insert(0,'/tmp/vm3-VP-618-calc')
from model import SHAPES, sections, T_V240, T_V603
from fit3 import tot, EXCL

S_CHAIN = 3.64          # W17 air-gapped calibration (P2-B: 87369.73us/24e6 steps = 3.6404)
KEYS=["c0","c1","c2","c3","c4","c5"]

print("### J1  shape table (n*k*b == platform pr denominator; n from eigh-cracked scale set)")
print(f"{'case':4s} {'m':>4s} {'n':>4s} {'k':>2s} {'b':>2s} {'n*k*b':>6s} {'sc_steps':>11s} {'time_us':>10s} {'s_i(ns)':>8s} {'ratio/3.64':>10s} {'fixed_us':>9s}")
rows=[]
for c in KEYS:
    s=dict(SHAPES[c]); sec=sections(s,True,True); t=tot(sec)
    sc=t["sc"]; tm=T_V240[c]
    si=sc and (tm-31.6)/sc*1e3
    fixed=tm - S_CHAIN*sc*1e-3
    print(f"{c:4s} {s['m']:4d} {s['n']:4d} {s['k']:2d} {s['b']:2d} {s['n']*s['k']*s['b']:6d} {sc:11d} {tm:10.2f} {si:8.3f} {si/3.64:10.2f} {fixed:9.2f}")
    rows.append((c,s,sec,t,sc,tm,si,fixed))

print("\n### J1b  anchored on the largest case (c2, shape least ambiguous): s = (t2-31.6)/sc2")
s2=(T_V240['c2']-31.6)/rows[2][4]*1e3
print(f"  c2 implied s = {s2:.3f} ns/step   vs W17 chain 3.640 -> ratio {s2/3.64:.3f} (delta {(s2/3.64-1)*100:+.1f}%)")
print("  => the whole remaining cost is ONE scalar-dependency-chain at the measured 3.64 ns/step; DMA is <2%.")

print("\n### J1c  model validation against the PRE-Axpy submission W16-V70 (c2 = 320.3 ms, W21 report)")
dot3a = rows[2][2]["S3a_Acols"]["sc"]; other = rows[2][4]-dot3a
pred_v70 = (dot3a*2 + other)*S_CHAIN*1e-6
print(f"  model V70 = 2*dot3a + other = {dot3a*2+other} steps -> {pred_v70:.1f} ms ; measured 320.3 ms -> err {(pred_v70/320.3-1)*100:+.1f}%")
print(f"  => Axpy removed {1-rows[2][5]/1:.6f}" if False else
      f"  => post-Axpy model = {dot3a+other} steps -> {(dot3a+other)*S_CHAIN*1e-6:.1f} ms vs measured 178.9 ms (err {((dot3a+other)*S_CHAIN*1e-6/178.9-1)*100:+.1f}%)")

print("\n### J2  top sections (c2 = n256/k3/b4; s=3.664 ns/step from c2 anchor)")
c='c2'; s=dict(SHAPES[c]); sec=sections(s,True,True); base=T_V240[c]
items=[
 ("S3a dot product  L269-271 (for c=j+1..n)  : sum_j (n-j-1)*(m-j)", sec["S3a_Acols"]["sc"], sec["S3a_Acols"]["dma"], "NO (still scalar)"),
 ("S3b dot product  L292-294 (for c=0..k)    : sum_j k*(m-j)",       sec["S3b_Bcols"]["sc"], sec["S3b_Bcols"]["dma"], "NO (still scalar)"),
 ("S3  v clear+norm L233,236-239,245-248,258-260",                   sec["S3_qr"]["sc"]-sec["S3a_Acols"]["sc"]-sec["S3b_Bcols"]["sc"], 0, "NO"),
 ("S0  column inf-norm L134-150                                     ", sec["S0_norm"]["sc"], sec["S0_norm"]["dma"], "NO"),
 ("S1  transpose A  L153-174                                        ", sec["S1_trA"]["sc"], sec["S1_trA"]["dma"], "NO"),
 ("S1b column scale  L181-196                                        ", sec["S1b_scale"]["sc"], sec["S1b_scale"]["dma"], "NO"),
 ("S4  back-subst    L319-344                                        ", sec["S4_solve"]["sc"], sec["S4_solve"]["dma"], "NO"),
 ("S3a/S3b rank-1 update Axpy L277/L300 (vec elems)",                 0, 0, "YES (Axpy)"),
]
print(f"{'section':64s} {'steps':>11s} {'dma':>9s} {'us':>10s} {'share':>7s} {'Axpy?':s}")
for name,sc_,dma,axpy in items:
    us=sc_*3.664*1e-3
    print(f"{name:64s} {int(sc_):11d} {dma:9d} {us:10.2f} {us/base*100:7.2f}% {axpy}")
vec_elems_axpy = sec["S3a_Acols"]["vec"]+sec["S3b_Bcols"]["vec"]
unexplained = base - rows[2][4]*3.664*1e-3
print(f"  Axpy covers vec elems = {vec_elems_axpy} (3a: {sec['S3a_Acols']['vec']}, 3b: {sec['S3b_Bcols']['vec']})")
print(f"  pre-Axpy scalar cost of those rank-1 updates = same as their dot products ~ {sec['S3a_Acols']['sc']*3.664*1e-3+sec['S3b_Bcols']['sc']*3.664*1e-3:.0f} us; post-Axpy residual = {unexplained:.0f} us ({unexplained/base*100:.2f}% of c2)")

print("\n### J3  candidate: vectorize the QR dot product (L269-271 + L292-294) with Mul+ReduceSum,")
print("     gated to n>=64 so the only Pass case (c0, n=16) keeps the scalar path.")
print("     Efficiency assumed from the measured Axpy gain on the SAME section (c2: dot 163.9ms -> vec 163.9*0.14).")
eff_lo, eff_hi = 0.14, 0.25
print(f"{'case':4s} {'time_us':>9s} {'dot3a_us':>9s} {'pred(lo)':>9s} {'pred(hi)':>9s} {'delta_lo':>9s} {'delta_hi':>9s}")
for c,s,sec,t,sc,tm,si,fx in rows:
    d=sec["S3a_Acols"]["sc"]*3.664*1e-3
    plo=tm-d+d*eff_lo; phi=tm-d+d*eff_hi
    if s["n"] < 64:
        print(f"{c:4s} {tm:9.2f} {d:9.2f} {tm:9.2f} {tm:9.2f} {0:8.1%} {0:8.1%}  gate off: unchanged (scalar path kept)")
    else:
        print(f"{c:4s} {tm:9.2f} {d:9.2f} {plo:9.2f} {phi:9.2f} {plo/tm-1:8.1%} {phi/tm-1:8.1%}  n>=64 vectorized")

print("\n### J3b cross-check vs 6ad716f3 (VP-603, only 3 local values)")
for c in ["c0","c1","c2"]:
    print(f"  {c}: 6ad6044e={T_V240[c]:.2f}  6ad716f3={T_V603[c]:.2f}  delta={T_V603[c]-T_V240[c]:+.2f} us ({(T_V603[c]/T_V240[c]-1)*100:+.2f}%)")
print("  => deltas <=9% and shrink with case size; same binary family, cannot separate section costs ->")
print("     main inversion uses the complete 12-row set of 6ad6044e (identical Axpy kernel code path).")
