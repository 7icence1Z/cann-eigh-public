#!/usr/bin/env python3
"""§1/§2：把 W571y_OPTION_B_VERIFY.md 的 720 格双簇压力测试原样搬到 n >= 65。

矩阵：n x gap x kmax x 30 样本 x UPLO{0,1}
判据：occ② = ‖VᵀV−I‖_F / 1e-4（题面 1e-4 门槛），另有 λ 与重构残差。
"""
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import s2lib as S
import hs571y as H

NS = [65, 100, 128, 200, 256]
GAPS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
KMAXS = [2, 3]
SAMPLES = 30
UPLOS = [0, 1]
EXE = None
SEEDBASE = 900000


def seed_of(n, gap, kmax, s):
    return (SEEDBASE + 100000 * NS.index(n) + 10000 * KMAXS.index(kmax)
            + 1000 * GAPS.index(gap) + s)


def one(args):
    exe, n, gap, kmax, uplo, s = args
    try:
        A = S.fam_clusters(n, seed_of(n, gap, kmax, s), kmax=kmax, gap=gap)
        rg, dref = S.realgap(A, uplo)
        r = S.measure(exe, A, uplo)
        j, oc = r["j"], r["oc"]
        return dict(n=n, gap=gap, kmax=kmax, uplo=uplo, s=s, realgap=rg,
                    orth=j["orth"], lam=j["lam"], recon=j["recon"],
                    o_orth=oc["orth"], o_lam=oc["lam"], o_recon=oc["recon"],
                    fin=j["fin"], kmax_out=r["kmax_out"], runs_out=r["runs_out"],
                    fail2=oc["orth"] > 1,
                    fail=(not j["fin"]) or oc["lam"] > 1 or oc["orth"] > 1 or oc["recon"] > 1)
    except Exception:
        return dict(n=n, gap=gap, kmax=kmax, uplo=uplo, s=s,
                    err=traceback.format_exc()[:500])


def main():
    global EXE
    EXE = str(H.build(H.HERE / "var_orig", 1))
    print("kernel md5 =", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"))
    cells = [(EXE, n, g, k, u, s) for n in NS for g in GAPS for k in KMAXS
             for u in UPLOS for s in range(SAMPLES)]
    out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one, cells, chunksize=4)):
            out.append(r)
            if r.get("err"):
                print("ERR", r["n"], r["gap"], r["kmax"], r["uplo"], r["s"], r["err"][:160])
            if (i + 1) % 180 == 0:
                print("... %d/%d" % (i + 1, len(cells)), flush=True)
    (S.LOG / "bigstress.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    rows = ["| n | gap | kmax | uplo | 格数 | 实测最小间隙 | ②超限 | 任判据失败 | max occ② | med occ② | max occλ | max occ③ | 实测kmax(众数) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in NS:
        for k in KMAXS:
            for u in UPLOS:
                for g in GAPS:
                    sub = [r for r in out if not r.get("err") and r["n"] == n and r["gap"] == g
                           and r["kmax"] == k and r["uplo"] == u]
                    if not sub:
                        continue
                    rg = min(r["realgap"] for r in sub)
                    oc2 = sorted(r["o_orth"] for r in sub)
                    med = oc2[len(oc2) // 2]
                    km = [r["kmax_out"] for r in sub]
                    rows.append("| %d | %.0e | %d | %d | %d | %.2e | %d | %d | %.4g | %.4g | %.4g | %.4g | %d |"
                                % (n, g, k, u, len(sub), rg,
                                   sum(1 for r in sub if r["fail2"]),
                                   sum(1 for r in sub if r["fail"]),
                                   max(oc2), med,
                                   max(r["o_lam"] for r in sub),
                                   max(r["o_recon"] for r in sub),
                                   max(set(km), key=km.count)))
    (S.LOG / "bigstress.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    ok = [r for r in out if not r.get("err")]
    print("cells ok=%d err=%d" % (len(ok), len(out) - len(ok)))
    print("②超限 %d/%d ; 任判据失败 %d/%d ; max occ② = %.4g"
          % (sum(1 for r in ok if r["fail2"]), len(ok),
             sum(1 for r in ok if r["fail"]), len(ok),
             max(r["o_orth"] for r in ok)))
    for n in NS:
        sub = [r for r in ok if r["n"] == n]
        print("  n=%-4d ②超限 %2d/%3d  max occ② %.4g"
              % (n, sum(1 for r in sub if r["fail2"]), len(sub),
                 max([r["o_orth"] for r in sub] or [0])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
