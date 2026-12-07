#!/usr/bin/env python3
"""§1/§2: 60 格基线 vs 修法 B 对照（6 形状 x 5 族 x 2 UPLO）。

输出： logs/grid60.json（逐格原始数据）+ logs/grid60.md（表）
计时： warm=30 reps=50 取中位数（硬规则 1）；同时记 est/vecOps 确定性代价代理。
"""
import json
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import hs571y as H

NS = [15, 16, 50, 64, 200, 256]
FAMS = ["random", "cluster", "tight", "laplacian", "scaled"]
UPLOS = [0, 1]
WARM, REPS = 30, 50
LOG = H.HERE / "logs"
LOG.mkdir(exist_ok=True)


def seed_of(n, fam, uplo):
    return 90000 + 1000 * (n % 97) + 37 * FAMS.index(fam) + uplo


def one_cell(args):
    exes, n, fam, uplo = args
    try:
        A = H.fam(fam, n, seed_of(n, fam, uplo))
        rec = dict(n=n, fam=fam, uplo=uplo, seed=seed_of(n, fam, uplo), err="")
        for tag in ("orig", "B"):
            exe = exes[tag]
            Ao, W, V, err = H.run(exe, A, uplo=uplo, warm=WARM, reps=REPS, stats=True)
            j = H.judge(A, uplo, W, V)
            oc = H.occ(j)
            e = H.est(err)
            ub = H.ub_budget(err)
            km, runs = H.kmax_of(W)
            d = rec.setdefault(tag, {})
            d.update(
                lam=j["lam"], orth=j["orth"], recon=j["recon"],
                o_lam=oc["lam"], o_orth=oc["orth"], o_recon=oc["recon"],
                fail=(not j["fin"]) or oc["lam"] > 1 or oc["orth"] > 1 or oc["recon"] > 1,
                kmax=km, runs=runs,
                est=e.get("est", 0), vecOps=e.get("vecOps", 0),
                vecElems=e.get("vecElems", 0),
                ubGet=e.get("ubGet", 0), ubSet=e.get("ubSet", 0),
                gmGet=e.get("gmGet", 0), gmSet=e.get("gmSet", 0),
                umed=H.median_us(err),
                ubtot=H.ub_budget(err).get("n", -1),
            )
            for l in err.splitlines():
                if l.startswith("[HS] UB total"):
                    d["ub_bytes"] = int(l.split("=")[1].split("B")[0])
                if l.startswith("[HS] L2 md5"):
                    d["md5"] = l.split("=")[1].split()[0]
        return rec
    except Exception:
        return dict(n=n, fam=fam, uplo=uplo, err=traceback.format_exc()[:600])


def main():
    exes = {"orig": str(H.build(H.HERE / "var_orig", 1)),
            "B": str(H.build(H.HERE / "var_B", 0))}
    # 锁 3 负向对照，随每次正式跑一起打一遍
    ok, msg = H.selftest_poison()
    print("poison selftest:", ok)
    if not ok:
        print(msg)
        return 1
    cells = [(exes, n, f, u) for n in NS for f in FAMS for u in UPLOS]
    out = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one_cell, cells)):
            out.append(r)
            if r.get("err"):
                print("ERR", r["n"], r["fam"], r["uplo"], r["err"][:300])
    out.sort(key=lambda r: (NS.index(r["n"]), FAMS.index(r["fam"]), r["uplo"]))
    (LOG / "grid60.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    # markdown
    L = []
    hdr = ("| n | 族 | u | 修 | λ rel | ‖VᵀV−I‖_F | occ② | recon | occ③ | kmax | 判 | vecOps | est | 中位 µs | UB B |")
    sep = "|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|"
    L += [hdr, sep]
    for r in out:
        if r.get("err"):
            L.append("| %d | %s | %d | — | 运行失败 | | | | | | | | | | |" % (r["n"], r["fam"], r["uplo"]))
            continue
        for tag in ("orig", "B"):
            d = r[tag]
            L.append("| %d | %s | %d | %s | %.2e | %.6g | %.4g | %.3e | %.4g | %d%s | %s | %d | %d | %.1f | %d |"
                     % (r["n"], r["fam"], r["uplo"], tag, d["lam"], d["orth"], d["o_orth"],
                        d["recon"], d["o_recon"], d["kmax"],
                        ("(runs=%s)" % d["runs"]) if d["kmax"] > 1 else "",
                        "FAIL" if d["fail"] else "pass",
                        d["vecOps"], d["est"], d["umed"], d.get("ub_bytes", -1)))
    (LOG / "grid60.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    # 汇总
    for tag in ("orig", "B"):
        f_o = sum(1 for r in out if not r.get("err") and r[tag]["fail"])
        f2_o = sum(1 for r in out if not r.get("err") and r[tag]["o_orth"] > 1)
        print("%-5s FAIL=%d/60  crit②超限=%d" % (tag, f_o, f2_o))
    return 0


if __name__ == "__main__":
    sys.exit(main())
