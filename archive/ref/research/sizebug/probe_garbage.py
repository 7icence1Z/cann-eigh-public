#!/usr/bin/env python3
"""附加探针：对侧（未测）三角塞毒。平台上 uplo='L' 时上三角是未定义内容（kernel 自己在
:3744-3746 写着 "the platform leaves garbage there"）。本探针把对侧三角塞 NaN / 1e30，
看它会不会穿透到结果里 —— 若穿透，就是一类"平台数据相关"的确定性风险。
"""
import json
import sys
import traceback

import numpy as np

import sb

NS = [2, 8, 15, 16, 17, 24, 25, 40, 50, 56, 64, 65, 72, 100, 128, 200, 255, 256]
OUT = sb.HERE / "logs"


def cells_for(A, uplo, poison):
    B = A.copy()
    n = B.shape[0]
    for i in range(n):
        for j in range(n):
            tested = (i >= j) if uplo == 0 else (i <= j)
            if not tested:
                B[i, j] = poison
    return B


def main():
    exe = str(sb.build(sb.HERE / "var_orig", host="mt", aline=1))
    res = []
    print("%-4s %-2s %-6s %-10s %-10s %-10s %-6s" % ("n", "u", "poison", "lam_occ", "orth_occ", "recon_occ", "判"))
    for n in NS:
        A = sb.fam("random", n, 41000 + n)
        for u in (0, 1):
            for pt, pv in (("nan", float("nan")), ("big", 1.0e30)):
                B = cells_for(A, u, pv)
                rec = dict(n=n, u=u, poison=pt)
                try:
                    W, V, err = sb.run(exe, B, uplo=u, blocks=sb.blockdim(n), tag="g")
                    if W is None:
                        rec.update(err=err[:200], fail=True)
                    else:
                        j = sb.judge(B, u, W, V)
                        o = sb.occ(j)
                        rec.update(lam_occ=o["lam"], orth_occ=o["orth"], recon_occ=o["recon"],
                                   fail=sb.fail(j),
                                   wfinite=bool(np.all(np.isfinite(W))),
                                   vfinite=bool(np.all(np.isfinite(V))))
                        print("%-4d %-2d %-6s %-10.3g %-10.3g %-10.3g %-6s" %
                              (n, u, pt, o["lam"], o["orth"], o["recon"],
                               "FAIL" if sb.fail(j) else "pass"), flush=True)
                except Exception:
                    rec["exc"] = traceback.format_exc()[:300]
                    print("n=%d u=%d %s EXC %s" % (n, u, pt, rec["exc"][:120]), flush=True)
                res.append(rec)
    (OUT / "garbage_probe.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    bad = [r for r in res if r.get("fail")]
    print("poison cells=%d 穿透(FAIL)=%d  n=%s" % (len(res), len(bad), sorted({r["n"] for r in bad})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
