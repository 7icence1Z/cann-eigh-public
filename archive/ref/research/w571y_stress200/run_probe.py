#!/usr/bin/env python3
"""① 证明 var_probe 的 W/V 与 var_orig 逐位相同（探针不改算术）；
   ② 在 §3 关心的格上采集 [PRB] 计数。"""
import json
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import s2lib as S
import hs571y as H

PROBE_DIR = Path(r"D:\cann2026\ref\research\w571y_stress200\var_probe")


def bits(A, B):
    a = np.ascontiguousarray(A, dtype="<f4").tobytes()
    b = np.ascontiguousarray(B, dtype="<f4").tobytes()
    return a == b


def one(args):
    e0, e1, n, gap, kmax, shape, scale, uplo, s = args
    try:
        key = "%d|%r|%d|%s|%r|%d" % (n, gap, kmax, shape, scale, s)
        A = S.fam_clusters(n, 300000 + zlib.crc32(key.encode()) % 600000,
                           kmax=kmax, gap=gap, shape=shape, scale=scale)
        _, W0, V0, _ = H.run(e0, A, uplo=uplo)
        _, W1, V1, err1 = H.run(e1, A, uplo=uplo)
        j = H.judge(A, uplo, W1, V1)
        oc = H.occ(j)
        rec = dict(n=n, gap=gap, kmax=kmax, shape=shape, scale=scale, uplo=uplo, s=s,
                   sameW=bits(W0, W1), sameV=bits(V0, V1),
                   o_orth=oc["orth"], orth=j["orth"], o_lam=oc["lam"], o_recon=oc["recon"],
                   fin=j["fin"], nanW=bool(np.any(~np.isfinite(W1))),
                   nanV=bool(np.any(~np.isfinite(V1))))
        for l in err1.splitlines():
            if l.startswith("[PRB]"):
                rec.setdefault("prb", []).append(l[6:])
        return rec
    except Exception:
        import traceback
        return dict(n=n, gap=gap, kmax=kmax, shape=shape, scale=scale, uplo=uplo, s=s,
                    err=traceback.format_exc()[:400])


def main():
    e0 = str(H.build(H.HERE / "var_orig", 1))
    e1 = str(H.build(PROBE_DIR, 1))
    print("orig  md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"))
    print("probe md5", H.md5f(PROBE_DIR / "linalg_eigh.cpp"))
    cells = []
    # 位等价检查：覆盖 aLine / n2Ub / GM 三条路
    for n in (1, 2, 5, 16, 64, 65, 100, 128, 200, 256):
        for g in (1e-3, 1e-6):
            for u in (0, 1):
                cells.append(("bit", n, g, 2, "bal", 1.0, u, 1))
    # 计数采集
    for n in (100, 128, 200, 256):
        for g in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
            for sh in ("bal", "one_last"):
                for s in (0, 1, 2):
                    cells.append(("probe", n, g, 2, sh, 1.0, 0, s))
    jobs = [(e0, e1) + c[1:] for c in cells]
    out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one, jobs, chunksize=2):
            out.append(r)
    (S.LOG / "probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    bitset = [r for r in out if not r.get("err") and r["n"] in (1, 2, 5, 16, 64, 65, 100, 128, 200, 256)
              and r["gap"] in (1e-3, 1e-6) and r["s"] == 1 and r["shape"] == "bal"]
    bad = [r for r in bitset if not (r.get("sameW") and r.get("sameV"))]
    print("位等价格数 = %d / %d ; 不一致 = %d" % (len(bitset) - len(bad), len(bitset), len(bad)))
    for r in bad:
        print("   DIFF n=%d gap=%.0e uplo=%d sameW=%s sameV=%s" % (r["n"], r["gap"], r["uplo"], r["sameW"], r["sameV"]))
    print()
    print("| n | gap | shape | s | UPLO | occ② | occλ | occ③ | W NaN | V NaN | MGS_UB g/d/r | MGS_GM g/d/r | N2QR split/itercap/rzero |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|---|---|")
    for r in out:
        if r.get("err") or "prb" not in r:
            continue
        p = " ".join(r["prb"])
        print("| %d | %.0e | %s | %d | %d | %.4g | %.4g | %.4g | %s | %s | %s |" %
              (r["n"], r["gap"], r["shape"], r["s"], r["uplo"], r["o_orth"], r["o_lam"],
               r["o_recon"], r["nanW"], r["nanV"], p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
