#!/usr/bin/env python3
"""§6: 修法 A 能否在 B 之上再贡献 —— var_BA(B+A) vs var_B 逐位对照。

静态已证：M1DALineInvit / M1DALineInvitOrth 只被 M1DALineSolve 调用（:4794/:4800），
而 M1DALineSolve 只在 :7371 的 `if (aLine)` 分支里调用；kSmallALine=false ⇒ 该分支
在编译期整块消失 ⇒ A 的两处改动不可能改变任何输出。
这里做逐位实证：36 格（n=15/16/50/64 x 5 族 + 双簇）上比较 W/V 的 IEEE 位串。
"""
import json
import sys

import numpy as np

import hs571y as H

LOG = H.HERE / "logs"


def main():
    eB = H.build(H.HERE / "var_B", 0)
    eBA = H.build(H.HERE / "var_BA", 0)     # A 的两处闸门改动不触碰 kSmallALine
    print("B  md5", H.md5f(H.HERE / "var_B" / "linalg_eigh.cpp"))
    print("BA md5", H.md5f(H.HERE / "var_BA" / "linalg_eigh.cpp"))
    rows = []
    for n in (15, 16, 50, 64):
        cases = [("random", None), ("cluster", None), ("tight", None),
                 ("laplacian", None), ("scaled", None), ("clu2", 1e-7)]
        for fam, gap in cases:
            A = H.fam(fam, n, 555 + n, gap=gap)
            out = {}
            for tag, e in (("B", eB), ("BA", eBA)):
                _, W, V, err = H.run(e, A, uplo=0, stats=True)
                out[tag] = (W.copy(), V.copy(), H.est(err))
            sw, dw = H.bits_equal(out["B"][0], out["BA"][0])
            sv, dv = H.bits_equal(out["B"][1], out["BA"][1])
            rows.append(dict(n=n, fam=fam, gap=gap, W_same=sw, V_same=sv,
                             W_maxabs=dw, V_maxabs=dv,
                             eB=out["B"][2].get("est", 0), eBA=out["BA"][2].get("est", 0),
                             vB=out["B"][2].get("vecOps", 0), vBA=out["BA"][2].get("vecOps", 0)))
            print("n=%-3d %-9s gap=%-6s W %s (max|d|=%.3g)  V %s (max|d|=%.3g)  est %d/%d vecOps %d/%d"
                  % (n, fam, gap, "same" if sw else "DIFF", dw, "same" if sv else "DIFF", dv,
                     rows[-1]["eB"], rows[-1]["eBA"], rows[-1]["vB"], rows[-1]["vBA"]))
    LOG.mkdir(exist_ok=True)
    (LOG / "fixA_on_B.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    nW = sum(1 for r in rows if not r["W_same"])
    nV = sum(1 for r in rows if not r["V_same"])
    ne = sum(1 for r in rows if r["eB"] != r["eBA"] or r["vB"] != r["vBA"])
    print("\n%d 格中：W 位不同 %d 格，V 位不同 %d 格，est/vecOps 不同 %d 格" % (len(rows), nW, nV, ne))
    return 0


if __name__ == "__main__":
    sys.exit(main())
