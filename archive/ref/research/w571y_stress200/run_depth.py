#!/usr/bin/env python3
"""n=200 平衡双簇：把 gap 从 1e-4（判题保证边界）往上推，看失效区有多深。
判题保证 = 最小相邻特征值相对间距 >= 1e-4。"""
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import s2lib as S
import hs571y as H


def one(a):
    e0, n, gap, sam, shape = a
    try:
        A = S.fam_clusters(n, 900000 + zlib.crc32(("%d|%r|%d|%s" % (n, gap, sam, shape)).encode()) % 99999,
                           kmax=2, gap=gap, shape=shape)
        _, W, V, err = H.run(e0, A, uplo=0)
        j = H.judge(A, 0, W, V)
        oc = H.occ(j)
        g = float(S.realgap(A, 0)[0])
        na = float(np.linalg.norm(A, 2))
        return dict(n=n, gap=gap, sam=sam, shape=shape, fin=j["fin"], o_orth=oc["orth"],
                    o_lam=oc["lam"], o_recon=oc["recon"], relgap=g / na)
    except Exception:
        import traceback
        return dict(n=n, gap=gap, sam=sam, shape=shape, err=traceback.format_exc()[:200])


def main():
    e0 = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"))
    jobs = []
    for n in (192, 200):
        for gap in (1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4, 1e-3):
            for sam in range(10):
                jobs.append((e0, n, gap, sam, "bal"))
    with ProcessPoolExecutor(max_workers=5) as ex:
        out = list(ex.map(one, jobs, chunksize=2))
    (S.LOG / "probe_depth.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print()
    print("| n | gap(输入) | 实测相对间距 | ②超限 | max occ② | med occ② | max occλ |")
    print("|---:|---:|---:|---:|---:|---:|---:|")
    for n in (192, 200):
        for gap in (1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4, 1e-3):
            sub = [r for r in out if not r.get("err") and r["n"] == n and r["gap"] == gap]
            if not sub:
                continue
            o = sorted(r["o_orth"] for r in sub)
            print("| %d | %.4g | %.4g | %d/%d | %.4g | %.4g | %.4g |" %
                  (n, gap, sub[0]["relgap"], sum(1 for r in sub if r["o_orth"] > 1), len(sub),
                   max(o), o[len(o) // 2], max(r["o_lam"] for r in sub)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
