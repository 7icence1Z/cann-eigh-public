import csv
UB=188416
rows=list(csv.DictReader(open(r'D:\cann2026\ref\research\_n_curve_out.csv',encoding='utf-8-sig')))
D={int(r['n']):r for r in rows}
print("--- 25 tightest (n<=256, by remaining bytes) ---")
srt=sorted([D[n] for n in range(1,257)],key=lambda r:int(r['rem']))[:25]
for r in srt: print("  n=%-4s remB=%-7s pct=%-6s aLine=%s n2Ub=%s sm=%s sec=%s"%(r['n'],r['rem'],r['pct'],r['aLine'],r['n2Ub'],r['sm'],r['sec']))
print()
print("--- value transitions n=1..256 ---")
prev=None
for n in range(1,257):
    t=D[n]['total']
    if t!=prev:
        print("  n=%-3d totalB=%-7s rem=%-7s sm=%-6s sz=%-5s sec=%s"%(n,t,D[n]['rem'],D[n]['sm'],D[n]['sz'],D[n]['sec']))
        prev=t
print()
print("--- n=55..70 and 195..210 detail ---")
for n in list(range(55,71))+list(range(195,211)):
    r=D[n]; print("  n=%-4s aLine=%s n2Ub=%s total=%-7s rem=%-7s pct=%s"%(n,r['aLine'],r['n2Ub'],r['total'],r['rem'],r['pct']))