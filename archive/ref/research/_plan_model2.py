# -*- coding: utf-8 -*-
"""Scenarios S0-S6, gain-per-person-hour, and the cells x scenario matrix."""
import json, os, math
D = os.path.dirname(os.path.abspath(__file__))
L15 = math.log(1.5)
SUF = ["20","27","32","36","3a","3e","42","46","4a","4e","52","56"]
NAME = ["c1","c2","c3","c4","c5","c6","c7","c8","c9","c10","c11","c12"]
NB = [(16,1),(64,4),(256,4),(15,1),(50,3),(200,3),(16,1),(64,4),(256,4),(15,1),(50,3),(200,3)]
def S1(t,tb):
    r = max(1.0, t/tb); return 100.0/(1.0+math.log(r)/L15)
j = json.loads(open(os.path.join(D,"_live_ranking_1104_0645.json"),'rb').read().decode('utf-8-sig'))
tb = {}
for t in j["testcases"]:
    tid = str(t.get("id") or t.get("_id"))
    for i,s in enumerate(SUF):
        if tid.endswith(s): tb[i] = t["tbest"]
TB = [tb[i] for i in range(12)]
for r in j["rows"]:
    if "Illll" in str((r.get("team") or {}).get("team_name","")):
        a = [None]*12
        for x in r["result"]:
            tid = str(x["testcase_id"])
            for i,s in enumerate(SUF):
                if tid.endswith(s): a[i] = x["time"]
        T = a
S0 = sum(S1(T[i],TB[i]) for i in range(12))/12
BD = {1:4.42, 4:5.88, 7:4.42, 10:5.88}                  # blockDim 20->4 / 20->3
PA = {i: 0.196*(NB[i][0]-2) for i in range(12) if NB[i][0] <= 64}
def apply(base, dt):
    t = list(base)
    for k,v in dt.items(): t[k] = t[k]-v
    return t
def score(t): return sum(S1(t[i],TB[i]) for i in range(12))/12

print("S0 baseline = %.4f" % S0)
tS1 = apply(T, BD);               S1v = score(tS1)
tS2 = apply(tS1, PA);             S2v = score(tS2)
print("S1 blockDim(batch>1)      = %.4f  (+%.4f)" % (S1v, S1v-S0))
print("S2 = S1 + Phase A         = %.4f  (+%.4f)" % (S2v, S2v-S0))
print("   per-cell r after S2:", " ".join("%.3f" % max(1.0,tS2[i]/TB[i]) for i in range(12)))

# --- Phase B models: pkgJ3 removes sync pairs. n=64: 139 -> 16 (-123); n=50 similar.
# unit price bracket: 0.196 (ref upper), and "no gain at all" lower bound.
def phaseB(base, pairs, price, cells):
    t = list(base)
    for i in cells:
        t[i] = t[i]-pairs*price
    return t
PAIRS = {1:123, 4:123, 7:123, 10:123}   # same code path, n=64 and n=50 alike (upper bound)
tS4 = list(tS2)
for i in PAIRS: tS4[i] = max(1.0, tS4[i]-PAIRS[i]*0.196)
print("S4 = S2 + PhaseB(full,@0.196) = %.4f  (+%.4f)" % (score(tS4), score(tS4)-S0))
print("   per-cell r:", " ".join("%.3f" % max(1.0,tS4[i]/TB[i]) for i in range(12)))
# Phase B on the four heavyweight cells only, price 0.10 (conservative centre)
tS3 = list(tS2)
for i in PAIRS: tS3[i] = max(1.0, tS3[i]-PAIRS[i]*0.10)
print("S3 = S2 + PhaseB(full,@0.10) = %.4f  (+%.4f)" % (score(tS3), score(tS3)-S0))
tS3b = list(tS2)
for i in (1,7): tS3b[i] = max(1.0, tS3b[i]-PAIRS[i]*0.10)
print("S3b = S2 + PhaseB on n=64 only (@0.10) = %.4f  (+%.4f)" % (score(tS3b), score(tS3b)-S0))
# S5: everything + n=200 :4969 hoist to r=8 ; S6: + n=256 col-slice r=16
tS5 = list(tS4); tS5[5] = 8.0*TB[5]; tS5[11] = 8.0*TB[11]
print("S5 = S4 + n=200 to r=8    = %.4f  (+%.4f)" % (score(tS5), score(tS5)-S0))
tS6 = list(tS5); tS6[2] = 16.0*TB[2]; tS6[8] = 16.0*TB[8]
print("S6 = S5 + n=256 to r=16   = %.4f  (+%.4f)" % (score(tS6), score(tS6)-S0))

print()
print("cells x scenario matrix")
hdr = ["t"]+["S0","S1","S2","S3","S3b","S4","S5","S6"]
print("%-4s %-9s %14s "%("","","")+ " ".join("%7s"%h for h in hdr[1:]))
rows = [(T,"S0"),(tS1,"S1"),(tS2,"S2"),(tS3,"S3"),(tS3b,"S3b"),(tS4,"S4"),(tS5,"S5"),(tS6,"S6")]
for i in range(12):
    print("%-4s %-9s %14.2f "%(NAME[i],str(NB[i]),T[i])+ " ".join("%7.2f"%S1(r[i],TB[i]) for r,_ in rows))

print()
print("gain per person-hour")
ph = {"blockDim batch>1 (pkgD2 rebase)":(S1v-S0,0.5),
      "Phase A (pkgG1 sync#1)":(S2v-S1v,1.5),
      "Phase B pkgJ3 (upper)":(score(tS4)-S2v,4.0),
      "Phase B pkgJ3 (centre)":(score(tS3)-S2v,4.0),
      "n=200 :4969 -> r=8":(S1(tS5[5],TB[5])+S1(tS5[11],TB[11])-S1(tS4[5],TB[4+7]) -0 + (S1(tS5[5],TB[5])-S1(tS4[5],TB[5])+S1(tS5[11],TB[11])-S1(tS4[11],TB[11]))/12, 5.0),
      "n=256 col-slice -> r=16":((S1(tS6[2],TB[2])-S1(tS5[2],TB[2])+S1(tS6[8],TB[8])-S1(tS5[8],TB[8]))/12,12.0),
      "n=256 .hi (2.7% of cell)":((S1(T[2]*0.974,TB[2])-S1(T[2],TB[2])+S1(T[8]*0.974,TB[8])-S1(T[8],TB[8]))/12,4.0),
      "FIXM+FIXMA (insurance)":(0.0,3.0),
      "R=14 (knife edge)":((sum(S1(max(1.0,T[i]-2.28),TB[i]) for i in (1,4,7,10))-sum(S1(T[i],TB[i]) for i in (1,4,7,10)))/12,0.3),
      }
for k,(g,h) in sorted(ph.items(), key=lambda kv: -(kv[1][0]/kv[1][1])):
    print("  %-34s gain %+7.3f  %5.1f 人时  => %+7.4f /人时" % (k,g,h,g/h))
