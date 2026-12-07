# -*- coding: utf-8 -*-
"""触发率扫描：w77-safe-v2 vs w84-dlaed6，200 个种子 × {64,100,128,200} × 两 uplo × 3 族。
逐矩阵比较 max|dW| 与 n_lam_bad，统计「因修复而 λ 误差下降」的种子数。"""
import sys, os, tempfile, json
sys.path.insert(0, r"D:\cann2026\tools\hostsim_w82")
import numpy as np, judge, run as R
from pathlib import Path

TMP = Path(tempfile.gettempdir())
ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
VAR = {"w77": ROOT / "w77-safe-v2", "w84": ROOT / "w84-dlaed6"}
FAMS = ["random", "cluster", "tight"]
SIZES = [64, 100, 128, 200]
UPLOS = [0, 1]
SEEDS = list(range(1, 201))
CH = 40


def run_chunk(v, n, uplo, seeds, tag):
    mats, effs = [], []
    for s in seeds:
        ai, ae = judge.make_A(n, FAM, uplo, s)
        mats.append(ai)
        effs.append(ae)
    mats = np.stack(mats).astype(np.float32)
    mf = TMP / f"tr_{tag}.bin"
    mats.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / f"tr_out_{tag}.bin"
    ok, msg = R.build_and_run(v, n, len(seeds), uplo, 9, 0, out, blocks=min(len(seeds), 40))
    if not ok:
        raise SystemExit("run failed: " + msg[:800])
    n2, b, A, W, V = R.load_out(out)
    res = []
    for k in range(b):
        r = judge.evaluate(effs[k], W.reshape(b, n)[k], V.reshape(b, n, n)[k])
        res.append((r["n_lam_bad"], r["max_dW"], r["orth"], r["rec"]))
    return res


summary = {}
detail = []
for FAM in FAMS:
    for n in SIZES:
        for uplo in UPLOS:
            seeds = SEEDS
            for c0 in range(0, len(seeds), CH):
                chunk = seeds[c0:c0 + CH]
                tag = f"{FAM}_{n}_{uplo}_{c0}"
                a = run_chunk(VAR["w77"], n, uplo, chunk, "a" + tag)
                b = run_chunk(VAR["w84"], n, uplo, chunk, "b" + tag)
                for s, ra, rb in zip(chunk, a, b):
                    detail.append(dict(fam=FAM, n=n, uplo=uplo, seed=s,
                                       bad77=ra[0], dW77=ra[1], o77=ra[2], r77=ra[3],
                                       bad84=rb[0], dW84=rb[1], o84=rb[2], r84=rb[3]))
            key = f"{FAM}_n{n}_U{uplo}"
            sub = [d for d in detail if d["fam"] == FAM and d["n"] == n and d["uplo"] == uplo]
            imp = sum(1 for d in sub if d["dW84"] < d["dW77"] * (1 - 1e-9))
            wor = sum(1 for d in sub if d["dW84"] > d["dW77"] * (1 + 1e-9))
            fixed = sum(1 for d in sub if d["bad77"] > 0 and d["bad84"] == 0)
            broke = sum(1 for d in sub if d["bad77"] == 0 and d["bad84"] > 0)
            bad77 = sum(1 for d in sub if d["bad77"] > 0)
            bad84 = sum(1 for d in sub if d["bad84"] > 0)
            summary[key] = dict(n=len(sub), improved=imp, worse=wor, fixed=fixed,
                                broke=broke, bad77=bad77, bad84=bad84)
            print("%-20s n=%3d 改善=%-3d 变差=%-3d 修好=%-3d 弄坏=%-3d (w77 坏 %d, w84 坏 %d)"
                  % (key, len(sub), imp, wor, fixed, broke, bad77, bad84), flush=True)

json.dump(detail, open(TMP / "trig_detail.json", "w"))
print("\n总计矩阵数:", len(detail))
print("改善:", sum(1 for d in detail if d["dW84"] < d["dW77"] * (1 - 1e-9)))
print("变差:", sum(1 for d in detail if d["dW84"] > d["dW77"] * (1 + 1e-9)))
print("w77 有坏 λ 的矩阵:", sum(1 for d in detail if d["bad77"] > 0))
print("w84 有坏 λ 的矩阵:", sum(1 for d in detail if d["bad84"] > 0))
print("orth 变差:", sum(1 for d in detail if d["o84"] > d["o77"] * (1 + 1e-9)))
print("rec  变差:", sum(1 for d in detail if d["r84"] > d["r77"] * (1 + 1e-9)))
