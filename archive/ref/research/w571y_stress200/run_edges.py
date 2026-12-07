#!/usr/bin/env python3
"""§5 + §4 + n2Ub 单调趋势（一个脚本，argv[1] 选子实验）。

  gap4   : §5 gap=1e-4（及 1e-5）密集测试 × 两种簇大小（bal/one_last/one_first）
  scale  : §4 STEDC scale-invariance（同谱，scale 从 1e3 到 1e-4）
  ntrend : n2Ub 路径上 n = 72..200 的 ②占用单调趋势
"""
import json
import sys
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import s2lib as S
import hs571y as H


def one(args):
    exe, tag, n, gap, kmax, shape, scale, uplo, s = args
    try:
        key = "%s|%d|%r|%d|%s|%r|%d" % (tag, n, gap, kmax, shape, scale, s)
        A = S.fam_clusters(n, 700000 + zlib.crc32(key.encode()) % 900000,
                           kmax=kmax, gap=gap, shape=shape, scale=scale)
        rg, dref = S.realgap(A, uplo)
        r = S.measure(exe, A, uplo)
        j, oc = r["j"], r["oc"]
        cn = S.colnorms(r["V"])
        return dict(tag=tag, n=n, gap=gap, kmax=kmax, shape=shape, scale=scale,
                    uplo=uplo, s=s, realgap=rg,
                    orth=j["orth"], lam=j["lam"], recon=j["recon"],
                    o_orth=oc["orth"], o_lam=oc["lam"], o_recon=oc["recon"], fin=j["fin"],
                    kmax_out=r["kmax_out"],
                    cn_min=float(np.min(cn)), cn_max=float(np.max(cn)),
                    nbad_cols=int(np.sum(np.abs(cn - 1.0) > 1e-3)))
    except Exception:
        return dict(tag=tag, n=n, gap=gap, kmax=kmax, shape=shape, scale=scale,
                    uplo=uplo, s=s, err=traceback.format_exc()[:400])


def grid_gap4():
    cells = []
    for n in (128, 200, 256):
        for k in (2, 3):
            for sh in ("bal", "one_last", "one_first"):
                for g in (1e-4, 1e-5):
                    for u in (0, 1):
                        for s in range(30):
                            cells.append(("gap4", n, g, k, sh, 1.0, u, s))
    return cells


def grid_scale():
    cells = []
    for n in (200, 256):
        for g in (1e-4, 1e-6):
            for sc in (1e3, 1.0, 1e-1, 1e-2, 1e-3, 1e-4):
                for s in range(10):
                    cells.append(("scale", n, g, 2, "bal", sc, 0, s))
    return cells


def grid_ntrend():
    cells = []
    for n in (72, 88, 104, 120, 136, 152, 168, 184, 200):
        for g in (1e-3, 1e-4, 1e-5):
            for s in range(10):
                cells.append(("ntrend", n, g, 2, "bal", 1.0, 0, s))
    return cells


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "gap4"
    cells = {"gap4": grid_gap4, "scale": grid_scale, "ntrend": grid_ntrend}[which]()
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("kernel md5 =", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), "cells =", len(cells))
    out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for i, r in enumerate(ex.map(one, [(exe,) + c for c in cells], chunksize=4)):
            out.append(r)
            if r.get("err"):
                print("ERR", r["tag"], r["n"], r["gap"], r.get("shape"), r["s"], r["err"][:150])
            if (i + 1) % 200 == 0:
                print("... %d/%d" % (i + 1, len(cells)), flush=True)
    (S.LOG / ("edge_%s.json" % which)).write_text(json.dumps(out, indent=1), encoding="utf-8")
    ok = [r for r in out if not r.get("err")]
    print("ok=%d err=%d" % (len(ok), len(out) - len(ok)))
    return out, ok


if __name__ == "__main__":
    main()
