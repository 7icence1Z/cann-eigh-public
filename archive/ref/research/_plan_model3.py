# -*- coding: utf-8 -*-
"""Final numbers: drift sensitivity on the real scenario ladder + reverse r requirements."""
import json, os, math
D = os.path.dirname(os.path.abspath(__file__))
L15 = math.log(1.5)
SUF = ["20","27","32","36","3a","3e","42","46","4a","4e","52","56"]
NAME = ["c1","c2","c3","c4","c5","c6","c7","c8","c9","c10","c11","c12"]
NB = [(16,1),(64,4),(256,4),(15,1),(50,3),(200,3),(16,1),(64,4),(256,4),(15,1),(50,3),(200,3)]
def S1(t,tb):
    r = max(1.0,t/tb); return 100.0/(1.0+math.log(r)/L15)
j = json.loads(open(os.path.join(D,"_live_ranking_1104_0645.json"),'rb').read().decode('utf-8-sig'))
tb = {}
for t in j["testcases"]:
    tid = str(t.get("id") or t.get("_id"))
    for i,s in enumerate(SUF):
        if tid.endswith(s): tb[i] = t["tbest"]
TBO = [tb[i] for i in range(12)]
for r in j["rows"]:
    if "Illll" in str((r.get("team") or {}).get("team_name","")):
        a = [None]*12
        for x in r["result"]:
            tid = str(x["testcase_id"])
            for i,s in enumerate(SUF):
                if tid.endswith(s): a[i] = x["time"]
        T = a
BD = {1:4.42, 4:5.88, 7:4.42, 10:5.88}
PA = {i: 0.196*(NB[i][0]-2) for i in range(12) if NB[i][0] <= 64}
def ap(base, dt, s=1.0):
    t = list(base)
    for k,v in dt.items(): t[k] = max(1.0, t[k]-v*s)
    return t
BDV = ap(T,BD); PAV = ap(BDV,PA)
J3  = {1:123, 4:123, 7:123, 10:123}
tS3 = list(PAV)
for i in J3: tS3[i] = max(1.0, tS3[i]-J3[i]*0.10)
tS4 = list(PAV)
for i in J3: tS4[i] = max(1.0, tS4[i]-J3[i]*0.196)
SETS = {"S0":T, "S1":BDV, "S2":PAV, "S3":tS3, "S4":tS4}
def sc(t,tbs): return sum(S1(t[i],tbs[i]) for i in range(12))/12
print("=== tbest drift (uniform x% faster) ===")
print("%-6s"%"tbest-"+" ".join("%9s"%k for k in SETS))
for x in (0.0,0.02,0.05,0.10,0.15):
    tbs=[b*(1-x) for b in TBO]
    print("%-6s"%(str(int(x*100))+"%")+" ".join("%9.3f"%sc(SETS[k],tbs) for k in SETS))
print()
print("=== realised gain vs S0 under drift ===")
print("%-6s"%"tbest-"+" ".join("%9s"%k for k in ("S1","S2","S3","S4")))
for x in (0.0,0.02,0.05,0.10,0.15):
    tbs=[b*(1-x) for b in TBO]; b0=sc(SETS["S0"],tbs)
    print("%-6s"%(str(int(x*100))+"%")+" ".join("%+9.3f"%(sc(SETS[k],tbs)-b0) for k in ("S1","S2","S3","S4")))
print()
print("=== what each cell needs (target 46.0 / 50.0 total) ===")
for tgt in (43.92, 46.0, 50.0):
    print(" target %.2f : per-cell 46.0-equivalent needs cells to ..." % tgt)
    for i in range(12):
        pass
# reverse: required time for the 8 small cells at fixed r
def need(target, cells):
    # binary search common r for the given cells, others at S2 value
    lo,hi=1.0,5.0
    for _ in range(60):
        mid=(lo+hi)/2
        t=list(PAV)
        for i in cells: t[i]=mid*TBO[i]
        if sc(t,TBO)<target: lo=mid
        else: hi=mid
    return (lo+hi)/2
print("  S2(blockDim+A)=%.3f.  To reach 43.92 : push the 4 heavyweight cells (c2,c5,c8,c11) to r=%.3f" % (sc(PAV,TBO), need(43.92,(1,4,7,10))))
print("  To reach 43.92 : push all 8 small cells to r=%.3f" % need(43.92,tuple(range(12))))
print("  To reach 46.00 : push the 4 heavyweight cells to r=%.3f" % need(46.0,(1,4,7,10)))
print("  To reach 46.00 : push all 8 small cells to r=%.3f" % need(46.0,tuple(range(12))))
print()
print("=== absolute saving needed on the 4 heavyweight cells (us) ===")
for target in (43.92,46.0):
    rq = need(target,(1,4,7,10))
    print("  target %.2f -> r=%.3f : c2 -%.1f, c5 -%.1f, c8 -%.1f, c11 -%.1f (us)" % (
        target, rq, PAV[1]-rq*TBO[1], PAV[4]-rq*TBO[4], PAV[7]-rq*TBO[7], PAV[10]-rq*TBO[10]))
print()
print("=== cells x S (scores) ===")
print("%-4s %-9s %12s"%("","","t")+" ".join("%8s"%k for k in SETS))
for i in range(12):
    print("%-4s %-9s %12.2f"%(NAME[i],str(NB[i]),T[i])+" ".join("%8.2f"%S1(SETS[k][i],TBO[i]) for k in SETS))
print()
print("=== n=200 lever (corrected) ===")
t=list(tS4); t[5]=8.0*TBO[5]; t[11]=8.0*TBO[11]
print("  S4 -> n=200 r=8 : %.4f (+%.4f)"%(sc(t,TBO),sc(t,TBO)-sc(tS4,TBO)))
t=list(tS4); t[5]=4.0*TBO[5]; t[11]=4.0*TBO[11]
print("  S4 -> n=200 r=4 : %.4f (+%.4f)"%(sc(t,TBO),sc(t,TBO)-sc(tS4,TBO)))
t=list(tS4); t[5]=PAV[5]-0.5*TBO[5]; t[11]=PAV[11]-0.5*TBO[11]
print("  S4 -> n=200 :4969 only (r 17.24->16.74) : %.4f (+%.4f)"%(sc(t,TBO),sc(t,TBO)-sc(tS4,TBO)))
