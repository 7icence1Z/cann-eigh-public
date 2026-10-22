#!/usr/bin/env python3
import glob, json, sys
sys.path.insert(0, "/tmp/vm3-VP607-n64/j1")
from probe_j1 import analyze
rows = []
for p in sorted(glob.glob("/tmp/vm3-VP607-n64/j1/out/pairs_n64_s*.txt"), key=lambda x: int(x.split("_s")[-1][:-4])):
    r = analyze(p); rows.append(r)
print(f"{'seed':>4} {'er':>8} {'nflip':>6} {'flip%':>7} {'nclu':>5} {'ndegc':>6} {'overlap':>8} {'er_floatgold':>13} {'flip_floatgold':>15} {'min_gap':>10}")
for i, r in enumerate(rows, 1):
    print(f"{i:>4} {r['er']:>8.4f} {r['n_flip']:>6} {100*r['flip_rate']:>6.2f}% {len(r['clusters']):>5} {r['n_degenerate_cols']:>6} {r['n_overlap']:>8} {r['er_vs_float_golden']:>13.5f} {r['n_flip_vs_float_golden']:>15} {r['min_gap']:>10.2e}")
er = [r['er'] for r in rows]
print(f"\nmean er={sum(er)/len(er):.5f} max_er={max(er):.5f} min_er={min(er):.5f}")
print("total flips =", sum(r['n_flip'] for r in rows), " (over", len(rows)*64, "cols)")
print("mean er_vs_float_golden =", sum(r['er_vs_float_golden'] for r in rows)/len(rows))
json.dump(rows, open("/tmp/vm3-VP607-n64/j1/j1_summary.json","w"), ensure_ascii=False, indent=1)
