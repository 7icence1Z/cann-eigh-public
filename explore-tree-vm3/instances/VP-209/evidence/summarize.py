#!/usr/bin/env python3
"""VP-209: aggregate the four shape dumps (b3 rows) into a table + simple correlations."""
import json, math, os

D = "/tmp/vm3-VP-209-cand"
tags = ["c0", "c1", "c6", "c8"]
rows = []
for t in tags:
    p = os.path.join(D, t + ".json")
    with open(p) as f:
        j = json.load(f)
    b3 = [b for b in j["batches"] if b["b"] == 3][0]
    rows.append((t, j["shape"], b3))

fields = ["x_lastlast", "R_nn", "invR_nn", "C_lastlast", "delta_max",
          "vhat_n", "B_last_row_norm", "Rcol_norm", "nv_last", "vtv_last"]

print("=== b3 candidate intermediate quantities (c0/c1/c6/c8) ===")
hdr = "case  shape(m,n,k,batch)        " + "".join(f"{f:>17}" for f in fields)
print(hdr)
for t, sh, b3 in rows:
    line = f"{t:4}  {str((sh['m'],sh['n'],sh['k'],sh['batch'])):26}"
    for f in fields:
        line += f"{b3[f]:17.9g}"
    print(line)

print("\n=== float bits of the four key quantities ===")
for t, sh, b3 in rows:
    print(f"{t}: x_lastlast={b3['x_lastlast_bits']} R_nn={b3['R_nn_bits']} "
          f"C_lastlast={b3['C_lastlast_bits']} vhat_n={b3['vhat_n_bits']}")

def corr(a, b):
    n = len(a)
    ma = sum(a) / n
    mb = sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((x - mb) ** 2 for x in b)
    if va == 0 or vb == 0:
        return float("nan")
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)

y = [r[2]["x_lastlast"] for r in rows]
print("\n=== Pearson r vs x_lastlast (n=4 shapes) ===")
for f in fields:
    x = [r[2][f] for r in rows]
    print(f"  {f:18} r = {corr(x, y):+.6f}   range=[{min(x):.6g}, {max(x):.6g}]")

# ratios
print("\n=== x_lastlast / C_lastlast ratio (expected 1/R_nn) ===")
for t, sh, b3 in rows:
    print(f"  {t}: ratio={b3['x_lastlast']/b3['C_lastlast']:.9g}  1/R_nn={b3['invR_nn']:.9g}")

print("\n=== delta_max / |x_lastlast| (update residual relative magnitude) ===")
for t, sh, b3 in rows:
    print(f"  {t}: {b3['delta_max']/abs(b3['x_lastlast']):.6g}")

print("\n=== b3 vs other batches: x_lastlast per batch ===")
for t in tags:
    with open(os.path.join(D, t + ".json")) as f:
        j = json.load(f)
    vals = [b["x_lastlast"] for b in j["batches"]]
    print(f"  {t}: " + ", ".join(f"b{i}={v:.7g}" for i, v in enumerate(vals)))
