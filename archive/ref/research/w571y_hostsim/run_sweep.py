#!/usr/bin/env python3
"""§7: n=1..64 全形状扫描（每个 n 一个随机对称阵 + 一个双簇阵），
回答「M1DSmSolve 在 n<=64 上到底能不能跑」。

同时给出 M1DSmFloats / M1DALineFloats 的预算对照与实测 UB 占用。
"""
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import hs571y as H

LOG = H.HERE / "logs"
LOG.mkdir(exist_ok=True)


def one(args):
    exes, n, kind = args
    try:
        A = H.fam("random", n, 70000 + n) if kind == "rand" else H.fam("clu2", n, 70000 + n, gap=1e-6)
        rec = dict(n=n, kind=kind)
        for tag in ("orig", "B"):
            Ao, W, V, err = H.run(exes[tag], A, uplo=0, stats=True)
            j = H.judge(A, 0, W, V)
            oc = H.occ(j)
            e = H.est(err)
            ub = -1
            for l in err.splitlines():
                if l.startswith("[HS] UB total"):
                    ub = int(l.split("=")[1].split("B")[0])
            bud = H.ub_budget(err)
            rec[tag] = dict(o_lam=oc["lam"], o_orth=oc["orth"], o_recon=oc["recon"],
                            orth=j["orth"], lam=j["lam"],
                            fail=(not j["fin"]) or oc["lam"] > 1 or oc["orth"] > 1 or oc["recon"] > 1,
                            kmax=H.kmax_of(W)[0], est=e.get("est", 0), vecOps=e.get("vecOps", 0),
                            ub=ub, smF=bud.get("M1DSmFloats", -1), alF=bud.get("M1DALineFloats", -1))
        return rec
    except Exception:
        return dict(n=n, kind=kind, err=traceback.format_exc()[:400])


def main():
    exes = {"orig": str(H.build(H.HERE / "var_orig", 1)),
            "B": str(H.build(H.HERE / "var_B", 0))}
    cells = [(exes, n, k) for n in range(1, 65) for k in ("rand", "clu2")]
    out = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(one, cells):
            out.append(r)
            if r.get("err"):
                print("ERR n=%d %s %s" % (r["n"], r["kind"], r["err"][:200]))
    (LOG / "sweep1_64.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = ["| n | kind | orig 判 | orig ②occ | orig UB B | B 判 | B ②occ | B UB B | M1DSmFloats | M1DALineFloats | B vecOps | B est |",
         "|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
    for r in out:
        if r.get("err"):
            L.append("| %d | %s | 运行失败 | | | | | | | | | |" % (r["n"], r["kind"]))
            continue
        L.append("| %d | %s | %s | %.4g | %d | %s | %.4g | %d | %d | %d | %d | %d |"
                 % (r["n"], r["kind"], "FAIL" if r["orig"]["fail"] else "pass", r["orig"]["o_orth"],
                    r["orig"]["ub"], "FAIL" if r["B"]["fail"] else "pass", r["B"]["o_orth"],
                    r["B"]["ub"], r["B"]["smF"], r["B"]["alF"], r["B"]["vecOps"], r["B"]["est"]))
    (LOG / "sweep1_64.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    ok = [r for r in out if not r.get("err")]
    print("cells=%d" % len(ok))
    for tag in ("orig", "B"):
        print("%-5s fail=%d/%d" % (tag, sum(1 for r in ok if r[tag]["fail"]), len(ok)))
    bad = [r for r in ok if r["B"]["fail"]]
    for r in bad:
        print("  B FAIL n=%d %s occ(lam=%.3g orth=%.3g recon=%.3g)"
              % (r["n"], r["kind"], r["B"]["o_lam"], r["B"]["o_orth"], r["B"]["o_recon"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
