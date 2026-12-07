import json, io
import numpy as np
rows = json.load(io.open(r"D:\cann2026\ref\research\w571y_hostsim\logs\grid60.json", encoding="utf-8"))
print("cells", len(rows))
for n in (15, 16, 50, 64, 200, 256):
    sub = [r for r in rows if r["n"] == n]
    o = [r["orig"] for r in sub]; b = [r["B"] for r in sub]
    def mx(l, k): return max(x[k] for x in l)
    def mn(l, k): return min(x[k] for x in l)
    print("n=%-4d occ2 orig [%.4g..%.4g]  B [%.4g..%.4g] | occ3 orig max %.4g B max %.4g | "
          "vecOps %d/%d = %.3f | est %d/%d = %.3f | UB %d/%d = %.3f | median_us med %.1f/%.1f"
          % (n, mn(o,'o_orth'), mx(o,'o_orth'), mn(b,'o_orth'), mx(b,'o_orth'),
             mx(o,'o_recon'), mx(b,'o_recon'),
             mx(o,'vecOps'), mx(b,'vecOps'), mx(b,'vecOps')/mx(o,'vecOps'),
             mx(o,'est'), mx(b,'est'), mx(b,'est')/mx(o,'est'),
             mx(o,'ub_bytes'), mx(b,'ub_bytes'), mx(b,'ub_bytes')/mx(o,'ub_bytes'),
             float(np.median([x['umed'] for x in o])), float(np.median([x['umed'] for x in b]))))
print()
print("kmax 分布 orig:", sorted({r['orig']['kmax'] for r in rows}), " B:", sorted({r['B']['kmax'] for r in rows}))
print("kmax!=1 格数:", sum(1 for r in rows if r['orig']['kmax']>1))
print("lam max rel err over 60:", max(max(r['orig']['lam'], r['B']['lam']) for r in rows))
print("worst occ2 orig %.4g  B %.4g" % (max(r['orig']['o_orth'] for r in rows), max(r['B']['o_orth'] for r in rows)))
print("worst occ3 orig %.4g  B %.4g" % (max(r['orig']['o_recon'] for r in rows), max(r['B']['o_recon'] for r in rows)))
print("worst occ1 orig %.4g  B %.4g" % (max(r['orig']['o_lam'] for r in rows), max(r['B']['o_lam'] for r in rows)))
# MD5 记录
print("md5 orig", rows[0]['orig'].get('md5'), " B", rows[0]['B'].get('md5'))
