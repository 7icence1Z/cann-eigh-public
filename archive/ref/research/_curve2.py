import sys
sys.path.insert(0, r'D:\cann2026\ref\research')
from _n_curve import budget, UB
anch = {50:146016, 64:182624, 200:181632, 256:160192}
# measured by hostsim (nrange sweep) - spot values
meas = {8:7296, 23:36380, 24:37184, 40:89600, 56:164736, 65:22416, 49:144364, 55:163036, 57:177932, 60:183296, 63:184508}
print("anchor check:")
for n,v in anch.items():
    b=budget(n); print("  n=%-4d model=%-7d anchor=%-7d %s  rem=%d"%(n,b['total'],v,"OK" if b['total']==v else "MISMATCH",b['rem']))
print("hostsim check:")
for n,v in sorted(meas.items()):
    b=budget(n); print("  n=%-4d model=%-7d measured=%-7d %s"%(n,b['total'],v,"OK" if b['total']==v else "MISMATCH"))
print()
print("=== 56..64 breakdown (pad effect) ===")
print("%-4s %-6s %-6s %-7s %-8s %-7s %-8s %-9s %-8s %-7s %-8s"%("n","pad","vst","VpUse","S6M","S6F","RbM","aU","qU","sz","sm"))
for n in range(55,65):
    b=budget(n); import _n_curve as C
    print("%-4d %-6d %-6d %-7d %-8d %-7d %-8d %-9d %-8d %-7d %-8d"%(n,C.padf(n),C.rows(n),C.vpuse(n),C.s6m(n),C.s6f(n),C.rbm(n),b['aU'],b['qU'],b['sz'],b['sm']))
print("%-4s %-10s %-10s %-10s"%("n","total","rem","rem%"))
for n in range(55,65):
    b=budget(n); print("%-4d %-10d %-10d %.1f%%"%(n,b['total'],b['rem'],100.0*b['rem']/UB))
print()
print("=== 192..200 ===")
print("%-4s %-6s %-7s %-6s %-10s %-10s %-6s"%("n","n2Ub","sec","secFits","total","rem","rem%"))
for n in range(190,201):
    b=budget(n); print("%-4d %-6d %-7d %-6d %-10d %-10d %.1f%%"%(n,b['n2Ub'],b['secret'],b['secFits'],b['total'],b['rem'],100.0*b['rem']/UB))
print()
print("=== region minima ===")
regs=[(1,8),(9,16),(17,32),(33,48),(49,50),(51,56),(57,64),(65,71),(72,200),(65,200),(201,255),(256,256)]
for lo,hi in regs:
    best=min(range(lo,hi+1), key=lambda n: budget(n)['rem'])
    b=budget(best)
    print("  n in [%3d,%3d]  min rem at n=%-4d rem=%-7d (%.1f%%)"%(lo,hi,best,b['rem'],100.0*b['rem']/UB))
print()
tight=sorted(range(1,257), key=lambda n: budget(n)['rem'])[:16]
print("=== tightest 16 ===")
for n in tight:
    b=budget(n); print("  n=%-4d total=%-7d rem=%-7d %.2f%%  (path=%s)"%(n,b['total'],b['rem'],100.0*b['rem']/UB, "aLine" if b['aLine'] else ("n2Ub" if b['n2Ub'] else "GM")))
print()
print("=== gate check ===")
g=[n for n in range(1,513) if budget(n)['gate']]
print("  n whose :7235 budget gate trips:", g)
print("  n whose :7244 n>256 return fires:", [n for n in range(1,513) if n>256][:3], "... count", len([n for n in range(1,513) if n>256]))
print("  min rem over 1..256 =", min(budget(n)['rem'] for n in range(1,257)))
print()
print("=== non-monotone spots (total drops as n grows) ===")
for n in range(2,257):
    a,b=budget(n-1)['total'],budget(n)['total']
    if b<a: print("  n=%-4d total %d -> %d  (%+d)"%(n,a,b,b-a))