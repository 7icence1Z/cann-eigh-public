# -*- coding: utf-8 -*-
"""触发率扫描（扩展版）：seeds 1..1000（n=200 用 1..500），3 族 × 4 n × 2 uplo。"""
import sys, os, tempfile, json
sys.path.insert(0, r"D:\cann2026\tools\hostsim_w82")
import numpy as np, judge, run as R
from pathlib import Path

TMP = Path(tempfile.gettempdir())
ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
VAR = {"w77": ROOT / "w77-safe-v2", "w84": ROOT / "w84-dlaed6"}
FAMS = ["random", "cluster", "tight"]
PLAN = [(64, 1000), (100, 1000), (128, 1000), (200, 500)]
UPLOS = [0, 1]
CH = 40


def run_chunk(v, n, uplo, seeds, fam, tag):
    mats, effs = [], []
    for s in seeds:
        ai, ae = judge.make_A(n, fam, uplo, s)
        mats.append(ai)
        effs.append(ae)
    mats = np.stack(mats).astype(np.float32)
    mf = TMP / f"tb_{tag}.bin"
    mats.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / f"tb_out_{tag}.bin"
    ok, msg = R.build_and_run(v, n, len(seeds), uplo, 9, 0, out, blocks=min(len(seeds), 40))
    if not ok:
        raise SystemExit("run failed: " + msg[:800])
    n2, b, A, W, V = R.load_out(out)
    res = []
    for k in range(b):
        r = judge.evaluate(effs[k], W.reshape(b, n)[k], V.reshape(b, n, n)[k])
        res.append((r["n_lam_bad"], r["max_dW"], r["orth"], r["rec"]))
    return res


detail = []
for fam in FAMS:
    for n, nmax in PLAN:
        for uplo in UPLOS:
            seeds = list(range(1, nmax + 1))
            for c0 in range(0, len(seeds), CH):
                chunk = seeds[c0:c0 + CH]
                tag = f"{fam}_{n}_{uplo}_{c0}"
                a = run_chunk(VAR["w77"], n, uplo, chunk, fam, "a" + tag)
                b = run_chunk(VAR["w84"], n, uplo, chunk, fam, "b" + tag)
                for s, ra, rb in zip(chunk, a, b):
                    detail.append(dict(fam=fam, n=n, uplo=uplo, seed=s,
                                       bad77=ra[0], dW77=ra[1], o77=ra[2], r77=ra[3],
                                       bad84=rb[0], dW84=rb[1], o84=rb[2], r84=rb[3]))
            sub = [d for d in detail if d["fam"] == fam and d["n"] == n and d["uplo"] == uplo]
            print("%-8s n=%3d U%d 累计=%-4d 改善=%-3d 修好=%-3d 变差=%-3d 弄坏=%-3d" % (
                fam, n, uplo, len(sub),
                sum(1 for d in sub if d["dW84"] < d["dW77"] * (1 - 1e-9)),
                sum(1 for d in sub if d["bad77"] > 0 and d["bad84"] == 0),
                sum(1 for d in sub if d["dW84"] > d["dW77"] * (1 + 1e-9)),
                sum(1 for d in sub if d["bad77"] == 0 and d["bad84"] > 0)), flush=True)
        json.dump(detail, open(TMP / "trig_detail_b.json", "w"))

print("\n=== 总计 %d 个矩阵 ===" % len(detail))
print("dW 改善 :", sum(1 for d in detail if d["dW84"] < d["dW77"] * (1 - 1e-9)))
print("dW 变差 :", sum(1 for d in detail if d["dW84"] > d["dW77"] * (1 + 1e-9)))
print("w77 有坏 λ:", sum(1 for d in detail if d["bad77"] > 0))
print("w84 有坏 λ:", sum(1 for d in detail if d["bad84"] > 0))
print("FAIL->PASS:", sum(1 for d in detail if d["bad77"] > 0 and d["bad84"] == 0))
print("PASS->FAIL:", sum(1 for d in detail if d["bad77"] == 0 and d["bad84"] > 0))
print("orth 变大:", sum(1 for d in detail if d["o84"] > d["o77"] * (1 + 1e-9)),
      " 最大倍数: %.4f" % max([d["o84"] / d["o77"] for d in detail if d["o77"] > 0] or [1]))
print("rec  变大:", sum(1 for d in detail if d["r84"] > d["r77"] * (1 + 1e-9)))
