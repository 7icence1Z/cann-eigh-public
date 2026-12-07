#!/usr/bin/env python3
"""§3 链路验证：aLine / n2Ub / GM 三条路在「kmax=2 塌缩簇」格上到底走了哪个分支。"""
import json
import re
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import s2lib as S
import hs571y as H

PROBE = Path(r"D:\cann2026\ref\research\w571y_stress200\var_probe")


def one(a):
    e0, e1, n, gap, kmax, shape = a
    try:
        key = "%d|%r|%d|%s" % (n, gap, kmax, shape)
        A = S.fam_clusters(n, 800000 + zlib.crc32(key.encode()) % 100000, kmax=kmax, gap=gap, shape=shape)
        _, W0, V0, _ = H.run(e0, A, uplo=0)
        _, W, V, err = H.run(e1, A, uplo=0)
        j = H.judge(A, 0, W, V)
        oc = H.occ(j)
        prb = {}
        for l in err.splitlines():
            if l.startswith("[PRB]"):
                for k, v in re.findall(r"(\w+)=(-?\d+)", l):
                    prb[k] = prb.get(k, 0) + int(v)
        same = (np.ascontiguousarray(W0, "<f4").tobytes() == np.ascontiguousarray(W, "<f4").tobytes() and
                np.ascontiguousarray(V0, "<f4").tobytes() == np.ascontiguousarray(V, "<f4").tobytes())
        return dict(n=n, gap=gap, kmax=kmax, shape=shape, same=same, fin=j["fin"],
                    o_orth=oc["orth"], o_lam=oc["lam"], o_recon=oc["recon"],
                    kmax_out=H.kmax_of(W)[0], prb=prb)
    except Exception:
        import traceback
        return dict(n=n, gap=gap, kmax=kmax, shape=shape, err=traceback.format_exc()[:400])


def main():
    e0 = str(H.build(H.HERE / "var_orig", 1))
    e1 = str(H.build(PROBE, 1))
    print("orig md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"),
          " probe md5", H.md5f(PROBE / "linalg_eigh.cpp"))
    jobs = []
    for n in (16, 32, 64, 65, 128, 200, 256):
        for gap in (1e-3, 1e-4, 1e-5):
            jobs.append((e0, e1, n, gap, 2, "bal"))
    with ProcessPoolExecutor(max_workers=5) as ex:
        out = list(ex.map(one, jobs, chunksize=1))
    (S.LOG / "probe_chain.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print()
    print("| n | gap | 位等价 | occ② | occλ | kmax(输出) | aLine: Invit/InvitOrth(MSQ)/SmallQL | MGS_GM 门/归一 | N2QR split |")
    print("|---:|---:|---|---:|---:|---:|---|---|---:|")
    for r in out:
        if r.get("err"):
            print("| %d | %.0e | ERR | %s |" % (r["n"], r["gap"], r["err"].splitlines()[-1][:60]))
            continue
        p = r["prb"]
        print("| %d | %.0e | %s | %.4g | %.4g | %d | %d / %d / %d | %d / %d | %d |" %
              (r["n"], r["gap"], "OK" if r["same"] else "DIFF", r["o_orth"], r["o_lam"], r["kmax_out"],
               p.get("invit", 0), p.get("invitOrth", 0), p.get("smallQL", 0),
               p.get("gate", 0), p.get("renorm", 0), p.get("split", 0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

