# -*- coding: utf-8 -*-
"""w77-safe-v2 vs w84-dlaed6：judge 5 族 × 2 uplo × 4 个尺寸，逐项对比。"""
import sys, os, tempfile, json
sys.path.insert(0, r"D:\cann2026\tools\hostsim_w82")
import numpy as np, judge, run as R
from pathlib import Path

TMP = Path(tempfile.gettempdir())
ROOT = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
VAR = {"w77": ROOT / "w77-safe-v2", "w84": ROOT / "w84-dlaed6"}
FAMS = ["random", "cluster", "tight", "laplacian", "scaled"]
SIZES = [(64, 1), (100, 8), (200, 2), (256, 4)]
SEED = 12345


def one(v, n, b, uplo, fam, tag):
    A_in, A_eff = judge.make_A(n, fam, uplo, SEED)
    mats = np.repeat(A_in[None, :, :], max(1, b), axis=0).astype(np.float32)
    mf = TMP / f"v84_{tag}.bin"
    mats.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / f"v84_out_{tag}.bin"
    ok, msg = R.build_and_run(v, n, max(1, b), uplo, 9, 0, out, blocks=min(max(1, b), 40))
    if not ok:
        return None, msg
    n2, bb, A, W, V = R.load_out(out)
    res = [judge.evaluate(A_eff, W.reshape(bb, n)[k], V.reshape(bb, n, n)[k]) for k in range(bb)]
    worst = max(res, key=lambda r: (r["n_lam_bad"], r["max_dW"]))
    return worst, ""


rows = []
for n, b in SIZES:
    for fam in FAMS:
        for uplo in (0, 1):
            line = {"n": n, "b": b, "fam": fam, "uplo": uplo}
            for name, v in VAR.items():
                r, msg = one(v, n, b, uplo, fam, f"{name}_{n}_{fam}_{uplo}")
                line[name] = r
                if r is None:
                    line[name + "_err"] = msg[:200]
            rows.append(line)
            def fmt(r):
                if r is None:
                    return "RUNFAIL"
                return "bad=%d dW=%.2e o=%.2e r=%.2e %s" % (
                    r["n_lam_bad"], r["max_dW"], r["orth"], r["rec"], "PASS" if r["ok"] else "FAIL")
            print("n=%-3d b=%d %-9s U%d | w77: %-52s | w84: %s" % (
                n, b, fam, uplo, fmt(line["w77"]), fmt(line["w84"])), flush=True)

json.dump(rows, open(TMP / "v84_val.json", "w"), indent=1)

# 汇总
def agg(name):
    bad = sum(1 for r in rows if r[name] and not r[name]["ok"])
    runf = sum(1 for r in rows if r[name] is None)
    return bad, runf

print("\n失败组合 w77=%s  w84=%s  （共 %d 组）" % (agg("w77"), agg("w84"), len(rows)))
# 对比：λ 指标
worse = same = better = 0
for r in rows:
    a, c = r["w77"], r["w84"]
    if not a or not c:
        continue
    if c["max_dW"] < a["max_dW"] * (1 - 1e-9):
        better += 1
    elif c["max_dW"] > a["max_dW"] * (1 + 1e-9):
        worse += 1
    else:
        same += 1
print("max|dW| 对比: 更小 %d / 相同 %d / 更大 %d" % (better, same, worse))
