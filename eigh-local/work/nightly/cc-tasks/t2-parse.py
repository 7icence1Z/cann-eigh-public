#!/usr/bin/env python3
"""解析 t2-scan.sh 产出的 raw/*.txt，生成汇总表 + 失败行清单。"""
import glob
import os
import re
import sys
from collections import defaultdict

RAW = sys.argv[1] if len(sys.argv) > 1 else "t2-scan-out/raw"

HDR = re.compile(r"^n=(\d+) batch=(\d+) uplo=(\d+) seed=(\d+)")
ROW = re.compile(
    r"\[batch (\d+)\] pr_V=([\d.]+) mism=(\d+)/(\d+) err_ratio=([\d.eE+-]+) "
    r"\| pr_w=([\d.]+) \| 反号列=(\d+)/(\d+) \| λ_relmax=([\d.eE+-]+)"
)
VERDICT = re.compile(r"\[batch (\d+)\] (PASS|FAIL)")

records = []          # 每 batch 一条
combo_missing = []    # 无输出的组合

for path in sorted(glob.glob(os.path.join(RAW, "*.txt"))):
    tag = os.path.basename(path)[:-4]
    with open(path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    if not lines:
        combo_missing.append((tag, "empty"))
        continue
    m = HDR.match(lines[0])
    if not m:
        combo_missing.append((tag, "no header: " + lines[0][:60]))
        continue
    n, batch, uplo, seed = map(int, m.groups())
    rows = {int(a): (float(b), int(c), int(d), float(e), float(f), int(g), int(h), float(i))
            for a, b, c, d, e, f, g, h, i in ROW.findall("\n".join(lines))}
    verd = {int(a): b for a, b in VERDICT.findall("\n".join(lines))}
    if len(rows) != batch:
        combo_missing.append((tag, f"parsed {len(rows)}/{batch} batches"))
    for b in range(batch):
        if b not in rows:
            continue
        prV, mism, ntot, er, prW, flip, ncols, lam = rows[b]
        records.append(dict(n=n, batch=batch, uplo=uplo, seed=seed, b=b,
                            prV=prV, mism=mism, ntot=ntot, er=er, prW=prW,
                            flip=flip, ncols=ncols, lam=lam,
                            verdict=verd.get(b, "?")))

# ---------- 汇总 ----------
combo = defaultdict(list)
for r in records:
    combo[(r["n"], r["batch"], r["uplo"], r["seed"])].append(r)

summary = []
for key, rs in combo.items():
    n, batch, uplo, seed = key
    npass = sum(1 for r in rs if r["verdict"] == "PASS")
    nfail = len(rs) - npass
    prVs = [r["prV"] for r in rs]
    prWs = [r["prW"] for r in rs]
    flips = [r["flip"] for r in rs]
    lams = [r["lam"] for r in rs]
    summary.append(dict(n=n, batch=batch, uplo=uplo, seed=seed,
                        npass=npass, ntot=len(rs), nfail=nfail,
                        prVmin=min(prVs), prVmax=max(prVs), prVavg=sum(prVs) / len(prVs),
                        prWmin=min(prWs), flipmax=max(flips), lampmax=max(lams)))

summary.sort(key=lambda d: (d["n"], d["uplo"], d["seed"], d["batch"]))

out = os.path.dirname(os.path.abspath(RAW))
with open(os.path.join(out, "summary.tsv"), "w", encoding="utf-8") as fh:
    fh.write("n\tbatch\tuplo\tseed\tpass/total\tprV_min\tprV_max\tprV_avg\tprW_min\tflip_max\tlam_relmax\n")
    for s in summary:
        fh.write(f"{s['n']}\t{s['batch']}\t{s['uplo']}\t{s['seed']}\t{s['npass']}/{s['ntot']}\t"
                 f"{s['prVmin']:.6f}\t{s['prVmax']:.6f}\t{s['prVavg']:.6f}\t"
                 f"{s['prWmin']:.6f}\t{s['flipmax']}\t{s['lampmax']:.3e}\n")

# ---------- 全量 batch 明细 ----------
with open(os.path.join(out, "batches.tsv"), "w", encoding="utf-8") as fh:
    fh.write("n\tbatch\tuplo\tseed\tb\tprV\tmism\tntot\tprW\tflip\tncols\tlam_relmax\tverdict\n")
    for r in sorted(records, key=lambda r: (r["n"], r["uplo"], r["seed"], r["batch"], r["b"])):
        fh.write(f"{r['n']}\t{r['batch']}\t{r['uplo']}\t{r['seed']}\t{r['b']}\t"
                 f"{r['prV']:.6f}\t{r['mism']}\t{r['ntot']}\t{r['prW']:.6f}\t"
                 f"{r['flip']}\t{r['ncols']}\t{r['lam']:.3e}\t{r['verdict']}\n")

# ---------- 控制台：签名匹配 ----------
print(f"combos={len(summary)} batches={len(records)} missing={len(combo_missing)}")
fails = [r for r in records if r["verdict"] == "FAIL"]
print(f"FAIL batches = {len(fails)} / {len(records)}")
print(f"FAIL combos  = {sum(1 for s in summary if s['nfail'] > 0)} / {len(summary)}")

# 签名：pr_V in [0.90,0.99] 且 pr_w == 1.0
sig = [r for r in records if 0.90 <= r["prV"] <= 0.99 and r["prW"] >= 1.0]
print(f"\n=== 签名匹配 (pr_V in [0.90,0.99] 且 pr_w=1.0): {len(sig)} ===")
for r in sorted(sig, key=lambda r: r["prV"])[:60]:
    print(f"  n={r['n']} batch={r['batch']} uplo={r['uplo']} seed={r['seed']} b={r['b']} "
          f"pr_V={r['prV']:.6f} mism={r['mism']}/{r['ntot']} pr_w={r['prW']:.6f} flip={r['flip']}")

# 更宽：任何 pr_V < 1 且 pr_w == 1
sig2 = [r for r in records if r["prV"] < 1.0 and r["prW"] >= 1.0]
print(f"\n=== 宽签名 (pr_V<1.0 且 pr_w=1.0): {len(sig2)} ===")
buck = defaultdict(int)
for r in sig2:
    if r["prV"] >= 0.99: buck["[0.99,1.0)"] += 1
    elif r["prV"] >= 0.95: buck["[0.95,0.99)"] += 1
    elif r["prV"] >= 0.90: buck["[0.90,0.95)"] += 1
    elif r["prV"] >= 0.50: buck["[0.50,0.90)"] += 1
    else: buck["[0,0.50)"] += 1
for k in sorted(buck, reverse=True):
    print(f"  {k}: {buck[k]}")

print("\n=== 按 n 汇总 FAIL ===")
for n in sorted({r["n"] for r in records}):
    rs = [r for r in records if r["n"] == n]
    f = [r for r in rs if r["verdict"] == "FAIL"]
    print(f"  n={n}: {len(f)}/{len(rs)} FAIL batches")

if combo_missing:
    print(f"\n=== 缺失/异常组合 {len(combo_missing)} ===")
    for t, why in combo_missing[:20]:
        print(f"  {t}: {why}")
