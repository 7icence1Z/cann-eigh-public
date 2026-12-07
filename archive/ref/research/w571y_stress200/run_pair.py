#!/usr/bin/env python3
"""§3 形状敏感性：把「簇」做成「一对 1e-4 的相邻对」而不是「上千个 1e-4 等距元素」，
看 aLine 的 kmax 门是否被绕开、② 是否炸。"""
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


def pair_fam(n, seed, gap, nrep=1, where=0.5):
    """谱 = linspace(-1,1)，把中间 nrep+1 个相邻特征值压到间距 gap；‖A‖₂≈1。"""
    rng = np.random.default_rng(seed)
    d = np.linspace(-1.0, 1.0, n)
    c = int(where * (n - 1))
    for t in range(1, nrep + 1):
        d[c + t] = d[c] + gap * t
    Q = H.rand_orth(n, rng)
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def one(a):
    e0, e1, n, gap, nrep, tag = a
    try:
        A = pair_fam(n, 1000 + n, gap, nrep)
        _, W0, V0, _ = H.run(e0, A, uplo=0)
        _, W, V, err = H.run(e1, A, uplo=0)
        j = H.judge(A, 0, W, V)
        oc = H.occ(j)
        p = {}
        for l in err.splitlines():
            if l.startswith("[PRB]"):
                for k, v in re.findall(r"(\w+)=(-?\d+)", l):
                    p[k] = p.get(k, 0) + int(v)
        same = (np.ascontiguousarray(W0, "<f4").tobytes() == np.ascontiguousarray(W, "<f4").tobytes() and
                np.ascontiguousarray(V0, "<f4").tobytes() == np.ascontiguousarray(V, "<f4").tobytes())
        return dict(n=n, gap=gap, nrep=nrep, tag=tag, same=same, fin=j["fin"], o_orth=oc["orth"],
                    o_lam=oc["lam"], o_recon=oc["recon"], kmax_out=int(H.kmax_of(W)[0]), prb=p)
    except Exception:
        import traceback
        return dict(n=n, gap=gap, nrep=nrep, tag=tag, err=traceback.format_exc()[:300])


def main():
    e0 = str(H.build(H.HERE / "var_orig", 1))
    e1 = str(H.build(PROBE, 1))
    print("orig md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"))
    jobs = []
    for n in (16, 32, 64, 200, 256):
        for gap in (1e-3, 1e-4, 1e-5, 1e-6):
            jobs.append((e0, e1, n, gap, 1, "pair2"))
            jobs.append((e0, e1, n, gap, 2, "trip3"))
    with ProcessPoolExecutor(max_workers=5) as ex:
        out = list(ex.map(one, jobs, chunksize=1))
    (S.LOG / "probe_pair.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print()
    print("| n | 簇形 | gap | 位等价 | occ② | occλ | kmax(输出) | Invit/Orth/SmallQL | MGS_GM门/归一 | N2QRsplit |")
    print("|---:|---|---:|---|---:|---:|---:|---|---|---:|")
    for r in out:
        if r.get("err"):
            print("| %d | %s | %.0e | ERR | %s |" % (r["n"], r["tag"], r["gap"], r["err"].splitlines()[-1][:40]))
            continue
        p = r["prb"]
        print("| %d | %s | %.0e | %s | %.4g | %.4g | %d | %d/%d/%d | %d/%d | %d |" %
              (r["n"], r["tag"], r["gap"], "OK" if r["same"] else "DIFF", r["o_orth"], r["o_lam"],
               r["kmax_out"], p.get("invit", 0), p.get("invitOrth", 0), p.get("smallQL", 0),
               p.get("gate", 0), p.get("renorm", 0), p.get("split", 0)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
