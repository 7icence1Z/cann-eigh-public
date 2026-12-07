# -*- coding: utf-8 -*-
"""阶段 A 的端到端「叠加」实测：var_base (b86cd8eb) vs var_pA (3e938834)。

矩阵族：cluster_gap(n, seed, gap=2.5e-4, k=2) —— 与 w571y_needrep/abl.py 逐字相同，
也就是历史基线 0.992188 那个族。
网格：n ∈ {15,16,50,64} × uplo ∈ {0,1} × 10 seed。

每格记录：
  * V / W 的 uint32 位模式是否**全等**（阶段 A 的硬 gate）
  * 判据④ pr（逐列符号对齐后的 isclose 命中率）
  * 判据①②③ 占用率
  * SetFlag/WaitFlag 计数（pairs = (V_S + S_V)/2，见报告 §5.0）
"""
import json
import sys
from pathlib import Path

import numpy as np

import dvlib as D

NS = [15, 16, 50, 64]
UPLOS = [0, 1]
SEEDS = [12345, 7, 20261104, 1, 2, 3, 4, 5, 6, 8]
GAP = 2.5e-4

TOL = 1e-4

VARS = ["var_base", "var_pA"]


def main():
    exes, exps = {}, {}
    for v in VARS:
        vd = D.HERE / v
        exes[v], _ = D.build(vd)
        exps[v] = ((vd / "linalg_eigh.cpp").as_posix(), D.md5f(vd / "linalg_eigh.cpp"))
        print("[build] %s md5=%s" % (v, exps[v][1]))

    rows = []
    for n in NS:
        for uplo in UPLOS:
            for seed in SEEDS:
                A = D.cluster_gap(n, seed, gap=GAP)
                rec = dict(n=n, uplo=uplo, seed=seed, gap=GAP)
                res = {}
                for v in VARS:
                    Ao, W, V, err = D.run(exes[v], A, uplo=uplo, exp=exps[v])
                    res[v] = (Ao, W, V, err)
                    pr, worst = D.pr_sign(A, uplo, V)
                    j = D.HS.judge(A, uplo, W, V)
                    o = D.HS.occ(j)
                    sc = D.sync_count(err) or {}
                    pairs = (sc.get("V_S", 0) + sc.get("S_V", 0)) // 2
                    rec[v] = dict(pr=pr, worst=worst, lam=o["lam"], orth=o["orth"],
                                  recon=o["recon"], fin=j["fin"],
                                  VS=sc.get("V_S"), SV=sc.get("S_V"),
                                  tot=sc.get("total"), pairs=pairs)
                # 位模式对拍
                sameV, dV = D.HS.bits_equal(res["var_base"][2], res["var_pA"][2])
                sameW, dW = D.HS.bits_equal(res["var_base"][1], res["var_pA"][1])
                # 判据④ 的硬口径：逐列 isclose 命中率必须 1.000000
                rec["sameV"] = bool(sameV)
                rec["sameW"] = bool(sameW)
                rec["maxdiffV"] = dV
                rec["maxdiffW"] = dW
                rows.append(rec)
                print("n=%-3d uplo=%d seed=%-9d  Vbit=%s Wbit=%s  pr %.6f->%.6f  "
                      "pairs %d->%d  lam%.2f orth%.2f rec%.2f"
                      % (n, uplo, seed, "EQ" if sameV else "NE", "EQ" if sameW else "NE",
                         rec["var_base"]["pr"], rec["var_pA"]["pr"],
                         rec["var_base"]["pairs"], rec["var_pA"]["pairs"],
                         rec["var_pA"]["lam"], rec["var_pA"]["orth"], rec["var_pA"]["recon"]))
                sys.stdout.flush()

    out = D.LOGS / "pA_result.json"
    out.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")

    # ---------------- 汇总
    print("\n==== SUMMARY ====")
    for n in NS:
        sub = [r for r in rows if r["n"] == n]
        allV = all(r["sameV"] for r in sub)
        allW = all(r["sameW"] for r in sub)
        pb = sorted(set(r["var_base"]["pairs"] for r in sub))
        pa = sorted(set(r["var_pA"]["pairs"] for r in sub))
        prb = [r["var_base"]["pr"] for r in sub]
        pra = [r["var_pA"]["pr"] for r in sub]
        print("n=%-3d cases=%d  Vbits_equal=%s Wbits_equal=%s  pairs(baseline)=%s "
              "pairs(pA)=%s  Δpairs=%s  pr_base min=%.6f  pr_pA min=%.6f"
              % (n, len(sub), allV, allW, pb, pa,
                 [x - y for x, y in zip(pa, pb)],
                 min(prb), min(pra)))
        badB = sorted(set(round(r["var_base"]["pr"], 6) for r in sub if r["var_base"]["pr"] < 1.0))
        badA = sorted(set(round(r["var_pA"]["pr"], 6) for r in sub if r["var_pA"]["pr"] < 1.0))
        print("      pr<1 baseline=%s  pr<1 pA=%s" % (badB, badA))
    nV = sum(1 for r in rows if not r["sameV"])
    nW = sum(1 for r in rows if not r["sameW"])
    print("TOTAL cases=%d  V-bit mismatches=%d  W-bit mismatches=%d" % (len(rows), nV, nW))
    occmax = max(max(r["var_pA"]["lam"], r["var_pA"]["orth"], r["var_pA"]["recon"]) for r in rows)
    print("pA 判据①②③ 最大占用率 = %.4f (<=1 即 Pass)" % occmax)
    return 0


if __name__ == "__main__":
    sys.exit(main())
