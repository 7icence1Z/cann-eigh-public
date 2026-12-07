# -*- coding: utf-8 -*-
import io, sys, math, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
L15 = math.log(1.5)
def cs(r): return 100/(1+math.log(r)/L15)
def slope(r):
    L = math.log(r)/L15
    return -100/(L15*(1+L)**2)
d = json.load(open("_tmp_board47.json", encoding="utf-8"))
TB = [t["tbest"] for t in d["testcases"]]
NB = [16,64,256,15,50,200,16,64,256,15,50,200]
O = [51.87,185.56,189155.68,49.71,153.78,13044.63,53.13,199.17,187579.48,48.77,153.33,13234.21]
K = math.log(1.01)/12.0
print("K = ln(1.01)/12 = " + repr(K))
rows = []
for c in range(12):
    r = O[c]/TB[c]
    rows.append((c+1, NB[c], r, slope(r), abs(slope(r))*K))
print("")
print("i,n,r,slope,每提速1个百分点")
for x in sorted(rows, key=lambda z: -z[4]):
    print("i=%2d n=%3d r=%9.4f slope=%9.3f  p1=%7.4f  p10=%6.3f" % (x[0], x[1], x[2], x[3], x[4], 10*x[4]))
print("")
print("max/min slope ratio = %.1f" % (abs(slope(1.2714))/abs(slope(180.8147))))
r = O[1]/TB[1]; r2 = r/1.1
print("check 格2 10pct exact: r %.4f -> %.4f cell %.4f -> %.4f total gain %+.4f ; marginal est %+.4f"
      % (r, r2, cs(r), cs(r2), (cs(r2)-cs(r))/12, abs(slope(r))*K*10))
print("")
r3 = [x["time"] for x in [q for q in d["rows"] if q["rank"] == 3][0]["result"]]
g = {}
for c in range(12):
    g[c] = (cs(O[c]/TB[c]) - cs(r3[c]/TB[c]))/12.0
print("四小格 1,4,7,10   = %+.4f" % sum(g[c] for c in (0,3,6,9)))
print("n=50/64 2,5,8,11 = %+.4f" % sum(g[c] for c in (1,4,7,10)))
print("八小格           = %+.4f" % sum(g[c] for c in (0,1,3,4,6,7,9,10)))
print("n=200 6,12       = %+.4f" % sum(g[c] for c in (5,11)))
print("n=256 3,9        = %+.4f" % sum(g[c] for c in (2,8)))
print("net              = %+.4f" % sum(g.values()))
print("")
print("小格 sum(cell pts) = %.4f ; /12 = %.4f ; share of 36.6145 = %.1f pct"
      % (sum(cs(O[c]/TB[c]) for c in (0,3,6,9)),
         sum(cs(O[c]/TB[c]) for c in (0,3,6,9))/12,
         100*sum(cs(O[c]/TB[c]) for c in (0,3,6,9))/sum(cs(O[c]/TB[c]) for c in range(12))))
