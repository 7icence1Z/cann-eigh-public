# -*- coding: utf-8 -*-
"""Definitive score model: baseline, slopes, lever deltas, scenarios, drift sensitivity, rank profile."""
import json, os, math

D = os.path.dirname(os.path.abspath(__file__))
L15 = math.log(1.5)
SUF = ["20", "27", "32", "36", "3a", "3e", "42", "46", "4a", "4e", "52", "56"]
NAME = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11", "c12"]
NB = [(16,1),(64,4),(256,4),(15,1),(50,3),(200,3),(16,1),(64,4),(256,4),(15,1),(50,3),(200,3)]

def S1(t, tb):
    r = max(1.0, t/tb)
    return 100.0/(1.0+math.log(r)/L15)

def slope(r):
    """|dS/dln r| at ratio r (clamped at r>=1)"""
    r = max(1.0, r)
    return 100.0/(L15*(1.0+math.log(r)/L15)**2)

def load(p):
    return json.loads(open(os.path.join(D,p),'rb').read().decode('utf-8-sig',errors='replace'))

def board(p):
    j = load(p)
    tb = {}
    for t in j["testcases"]:
        tid = str(t.get("id") or t.get("_id"))
        for i,s in enumerate(SUF):
            if tid.endswith(s): tb[i] = t["tbest"]
    return j, [tb[i] for i in range(12)]

cur_p = "_live_ranking_1104_0645.json"
j, TB = board(cur_p)
rows = sorted(j["rows"], key=lambda r: int(r["rank"]))

def rowtimes(r):
    arr = [None]*12
    for x in r["result"]:
        tid = str(x["testcase_id"])
        for i,s in enumerate(SUF):
            if tid.endswith(s): arr[i] = x["time"]
    return arr

OURS = None
for r in rows:
    nm = str((r.get("team") or {}).get("team_name",""))
    if "Illll" in nm:
        OURS = (r, rowtimes(r))
OUR, T = OURS

print("="*100)
print("A. BASELINE (live 11-04 06:45, tbest current)   our submission =", OUR.get("create_time"))
print("%-4s %-9s %12s %10s %9s %8s %10s %12s" % ("cell","(n,b)","t","tbest","r","score","|dS/dlnr|","+1% on this cell->dSum"))
tot = 0.0
for i in range(12):
    s = S1(T[i], TB[i]); tot += s; r = max(1.0,T[i]/TB[i])
    print("%-4s %-9s %12.2f %10.2f %9.4f %8.2f %10.2f %12.4f" % (
        NAME[i], str(NB[i]), T[i], TB[i], r, s, slope(r), slope(r)*0.01/12))
print("SUM/12 = %.4f   (board %.2f)" % (tot/12, OUR["score"]))
print("8 small cells sum = %.2f ; 4 big cells sum = %.2f" % (
    sum(S1(T[i],TB[i]) for i in range(12) if NB[i][0]<=64), sum(S1(T[i],TB[i]) for i in range(12) if NB[i][0]>64)))

print()
print("="*100)
print("B. SLOPE FACTS")
rs = [max(1.0,T[i]/TB[i]) for i in range(12)]
print("  max slope (r=1) = %.2f ; min slope at our worst r=%.1f -> %.3f ; ratio = %.2f x" % (
    100.0/L15, max(rs), min(slope(r) for r in rs), (100.0/L15)/min(slope(r) for r in rs)))
print("  per-cell 1%% speedup -> dSum (small cells): %s" % ", ".join("%.3f" % (slope(r)*0.01/12) for r in rs[:8]))
print("  => a 1%% speedup on ONE small cell = +%.4f total ; on ALL EIGHT small cells = +%.4f" % (
    sum(slope(rs[i])*0.01/12 for i in range(12) if NB[i][0]<=64)/8,
    sum(slope(rs[i])*0.01/12 for i in range(12) if NB[i][0]<=64)))

print()
print("="*100)
print("C. RANK PROFILE (live)")
for r in rows[:6]:
    a = rowtimes(r); nm = str((r.get("team") or {}).get("team_name",""))
    rr = [max(1.0,a[i]/TB[i]) if a[i] else None for i in range(12)]
    sc = sum(S1(a[i],TB[i]) if a[i] else 0 for i in range(12))/12
    print("rank %-2s %-16s score=%6.2f calc=%6.2f  r=[%s]" % (
        r["rank"], nm[:16], r["score"], sc, " ".join("%7.3f"%x if x else "   -   " for x in rr)))
    # headroom: if every cell went to r=1.2 / r=1.0
    print("        hypothetical all r=1.2 -> %.2f ; all r=1.0 -> %.2f" % (
        sum(100.0/(1+math.log(1.2)/L15) if a[i] else 0 for i in range(12))/12,
        sum(100.0 if a[i] else 0 for i in range(12))/12))

print()
print("="*100)
print("D. LEVERS (dt per cell, in board time units) applied on the CURRENT baseline")
def report(name, dt, note=""):
    t2 = [max(1.0, T[i]-dt[i]) for i in range(12)]
    tot2 = sum(S1(t2[i],TB[i]) for i in range(12))/12
    print("  %-34s dSum = %+7.4f -> %.4f   %s" % (name, tot2-tot/12, tot2, note))
    return tot2

z = [0.0]*12
def mk(d):
    a = [0.0]*12
    for k,v in d.items(): a[k] = v
    return a

BD = mk({0:9.12, 1:4.42, 3:9.12, 4:5.88, 6:9.12, 7:4.42, 9:9.12, 10:5.88})
BD_b34 = mk({1:4.42, 4:5.88, 7:4.42, 10:5.88})           # only batch>1 cells realise
BD_b1 = mk({0:9.12, 3:9.12, 6:9.12, 9:9.12})
PA = mk({i: 0.196*(NB[i][0]-2) for i in range(12) if NB[i][0] <= 64})
report("blockDim (full, as documented)", BD)
report("blockDim (only batch>1 cells)", BD_b34)
report("blockDim (only batch=1 cells)", BD_b1)
report("phase A (0.196*(n-2))", PA)
report("blockDim + phase A", [BD[i]+PA[i] for i in range(12)])
# phase B: eight cells to r=1.2 (from wherever they are after A)
tA = [T[i]-BD[i]-PA[i] for i in range(12)]
tB = list(tA)
for i in range(12):
    if NB[i][0] <= 64: tB[i] = 1.2*TB[i]
totB = sum(S1(tB[i],TB[i]) for i in range(12))/12
print("  %-34s dSum = %+7.4f -> %.4f" % ("blockDim+A+B (8 cells to r=1.2)", totB-tot/12, totB))
# n=200 :4969 lever
for target, lbl in ((11.5,"r->11.5"), (12.0,"r->12"), (8.0,"r->8"), (4.0,"r->4")):
    t2 = list(T)
    t2[5] = target*TB[5]; t2[11] = target*TB[11]
    tot2 = sum(S1(t2[i],TB[i]) for i in range(12))/12
    print("  %-34s dSum = %+7.4f -> %.4f" % ("n=200 only: "+lbl, tot2-tot/12, tot2))
# n=256 column slicing
for target in (16.0, 8.0, 4.0):
    t2 = list(T)
    t2[2] = target*TB[2]; t2[8] = target*TB[8]
    tot2 = sum(S1(t2[i],TB[i]) for i in range(12))/12
    print("  %-34s dSum = %+7.4f -> %.4f" % ("n=256 only: r->%g" % target, tot2-tot/12, tot2))
# GM-scalar marginal levers on n=256: % of t that is GM scalar
for frac, lbl in ((0.0974,".hi dead .lo (530398/5447388)"), (0.0962,"L1 tail perm (524288)"),
                  (0.0878,"eg C (-478296)"), (0.0760,"pitch (14.7ms/193ms)")):
    t2 = list(T)
    t2[2] = T[2]*(1-frac); t2[8] = T[8]*(1-frac)
    tot2 = sum(S1(t2[i],TB[i]) for i in range(12))/12
    print("  %-34s dSum = %+7.4f -> %.4f" % ("n=256 "+lbl, tot2-tot/12, tot2))

print()
print("="*100)
print("E. tbest DRIFT SENSITIVITY  (tbest uniformly * (1-x))")
def with_drift(x):
    tb = [b*(1.0-x) for b in TB]
    base = sum(S1(T[i],tb[i]) for i in range(12))/12
    out = {"S0": base}
    for nm, dt in (("S1",BD), ("S2",[BD[i]+PA[i] for i in range(12)]),
                   ("S1b",BD_b34)):
        t2 = [max(1.0,T[i]-dt[i]) for i in range(12)]
        out[nm] = sum(S1(t2[i],tb[i]) for i in range(12))/12
    # S3: A + half of B (reach partway)
    # model B as: 8 cells move from their post-A r to r=1.2*  -- linear in ln r, so scale
    tA2 = [max(1.0,T[i]-BD[i]-PA[i]) for i in range(12)]
    tB2 = list(tA2)
    for i in range(12):
        if NB[i][0] <= 64:
            rA = tA2[i]/tb[i]; tB2[i] = (rA**0.5)*(1.2**0.5)*tb[i]   # halfway in log space
    out["S3"] = sum(S1(tB2[i],tb[i]) for i in range(12))/12
    tB3 = [1.2*tb[i] if NB[i][0] <= 64 else T[i] for i in range(12)]
    out["S4"] = sum(S1(tB3[i],tb[i]) for i in range(12))/12
    return out
print("%-8s %10s %10s %10s %10s %10s %10s" % ("tbest -x","S0","S1","S1b","S2","S3","S4"))
for x in (0.0, 0.02, 0.05, 0.10):
    o = with_drift(x)
    print("%-8s %10.4f %10.4f %10.4f %10.4f %10.4f %10.4f" % (
        "%d%%" % round(x*100), o["S0"], o["S1"], o["S1b"], o["S2"], o["S3"], o["S4"]))
print()
print("  -> realized gain of each lever under drift:")
print("%-8s %10s %10s %10s %10s" % ("tbest -x","S1-S0","S1b-S0","S2-S0","S4-S0"))
for x in (0.0, 0.02, 0.05, 0.10):
    o = with_drift(x)
    print("%-8s %10.4f %10.4f %10.4f %10.4f" % ("%d%%" % round(x*100),
        o["S1"]-o["S0"], o["S1b"]-o["S0"], o["S2"]-o["S0"], o["S4"]-o["S0"]))
