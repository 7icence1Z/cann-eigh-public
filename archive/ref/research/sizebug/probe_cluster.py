#!/usr/bin/env python3
"""附加扫描：簇谱族（判题口径 clu2(gap=1e-4) 与 3 重簇 cluster(gap=1e-2)）。
目的：random 族下 kmax 恒为 1，`:4799 kmax >= 3` 与 `:4276 e-s >= 3` 两道闸永不触发，
      所以「n ≤ 64 的两簇塌缩」这一类缺陷只能在这个族上看出来。
n ∈ [2,64]（aLine 全域，逐点）+ 8 个大 n 代表点。
"""
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sb

sys.path.insert(0, str(sb.HERE.parent / "w571y_hostsim"))
import hs571y as H2  # noqa: E402  （只借它的矩阵族与谱簇统计）

VARIANTS = ["orig", "FIXM", "FIXMA"]
OUT = sb.HERE / "logs"
FAMS = [("clu2", 1e-4), ("cluster", None)]
BIG = [65, 72, 100, 128, 200, 255, 256]


def one(args):
    exes, n, u, fam, gap = args
    rec = dict(n=n, u=u, fam=fam, gap=gap, seed=91000 + n)
    try:
        A = H2.fam(fam, n, rec["seed"], gap=gap)
        lam = np.linalg.eigvalsh(sb.eff(A, u))
        # 用参考谱算"有几个真簇"（gap 小于 1e-4*谱宽 算同一簇）
        w = np.sort(lam)
        width = max(w[-1] - w[0], 1e-30)
        tol = 1e-4 * width
        runs, cur = [], 1
        for i in range(1, n):
            if (w[i] - w[i - 1]) < tol:
                cur += 1
            else:
                runs.append(cur); cur = 1
        runs.append(cur)
        rec["kmax_ref"] = max(runs)
        for tag in VARIANTS:
            W, V, err = sb.run(exes[tag], A, uplo=u, blocks=sb.blockdim(n), tag="c")
            d = rec.setdefault(tag, {})
            if W is None:
                d.update(err=err[:200], fail=True, lam_occ=-1, orth_occ=-1, recon_occ=-1)
                continue
            j = sb.judge(A, u, W, V)
            o = sb.occ(j)
            d.update(lam_occ=o["lam"], orth_occ=o["orth"], recon_occ=o["recon"],
                     orth=j["orth"], fail=sb.fail(j))
        return rec
    except Exception:
        rec["exc"] = traceback.format_exc()[:400]
        return rec


def main():
    exes = {}
    for tag, d in (("orig", "var_orig"), ("FIXM", "var_FIXM"), ("FIXMA", "var_FIXMA")):
        exes[tag] = str(sb.build(sb.HERE / d, host="mt", aline=1))
    cells = []
    for fam, gap in FAMS:
        for n in list(range(2, 65)) + BIG:
            for u in (0, 1):
                cells.append((exes, n, u, fam, gap))
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one, cells, chunksize=4)):
            res.append(r)
            if (i + 1) % 64 == 0:
                print("  %d/%d %.0fs" % (i + 1, len(cells), time.time() - t0), flush=True)
    res.sort(key=lambda r: (r["fam"], r["n"], r["u"]))
    (OUT / "cluster_scan.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("cells=%d elapsed=%.0fs" % (len(res), time.time() - t0))
    for tag in VARIANTS:
        f = [r for r in res if r.get(tag, {}).get("fail")]
        print("  %-5s FAIL=%d" % (tag, len(f)))
        for r in f:
            d = r[tag]
            print("    n=%-4d u=%d %-7s kmax_ref=%d  lam=%.3g orth=%.3g recon=%.3g"
                  % (r["n"], r["u"], r["fam"], r.get("kmax_ref", -1),
                     d.get("lam_occ", -1), d.get("orth_occ", -1), d.get("recon_occ", -1)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
