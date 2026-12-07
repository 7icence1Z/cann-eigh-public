#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：n=72..200 趋势 + 门控候选量的实测分布。

对每个 n：fam_clusters(kmax=2, bal, gap) + 随机谱（random），跑 var_orig，
记录 occ②、簇内/簇间分解，以及**门控候选量**（由 kernel 输出的 W 直接算）：
    gmin  = min_j (W[j+1]-W[j])
    width = W[n-1]-W[0]
    r     = gmin / width
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402

EXE = None


def gmin_stat(W):
    w = np.asarray(W, np.float64).ravel()
    n = w.size
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    d = np.diff(w)
    width = w[-1] - w[0]
    g = float(np.min(d))
    return g, width, g / width if width > 0 else float("inf")


def split_stats(V, n, kmax):
    V = np.asarray(V, np.float64)
    if V.ndim == 3:
        V = V[0]
    G = V.T @ V - np.eye(n)
    iu = np.triu_indices(n, 1)
    A = np.abs(G[iu])
    b = n // kmax
    bounds = [b * i for i in range(kmax)] + [n]
    k = np.zeros(n, np.int64)
    for c in range(len(bounds) - 1):
        k[bounds[c]:bounds[c + 1]] = c
    intra = (k[iu[0]] == k[iu[1]])
    out = {}
    for nm, m in (("intra", intra), ("inter", ~intra)):
        a = A[m]
        out[nm] = dict(np=int(a.size), n5=int((a > 5e-7).sum()),
                       fro=float(np.sqrt(2.0 * (a * a).sum())))
    out["diag_max"] = float(np.abs(np.diag(G)).max())
    tot = out["intra"]["fro"] ** 2 + out["inter"]["fro"] ** 2
    out["sh_intra"] = out["intra"]["fro"] ** 2 / tot if tot > 0 else 0.0
    return out


def one(a):
    exe, kind, n, gap, s = a
    try:
        if kind == "clu":
            A = S.fam_clusters(n, 910000 + s, kmax=2, gap=gap, shape="bal")
        else:
            A = H.fam("random", n, 770000 + s)
        r = S.measure(exe, A, 0)
        j, oc = r["j"], r["oc"]
        g, width, ratio = gmin_stat(r["V"] if False else r["W"])
        st = split_stats(r["V"], n, 2) if kind == "clu" else {}
        return dict(kind=kind, n=n, gap=gap, s=s, occ2=oc["orth"],
                    occ_lam=oc["lam"], gmin=g, width=width, ratio=ratio, **st)
    except Exception as e:
        return dict(kind=kind, n=n, gap=gap, s=s, err=repr(e)[:200])


def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    cells = []
    for n in (72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176, 184, 192, 200):
        for s in range(3):
            cells.append((exe, "clu", n, 1e-4, s))
    for n in (128, 200):
        for s in range(3):
            cells.append((exe, "rand", n, 0.0, s))
    for n in (200,):
        for g in (1.5e-4, 1.25e-4, 1.2e-4):
            for s in range(3):
                cells.append((exe, "clu", n, g, s))
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, cells, chunksize=1))
    for r in rows:
        if r.get("err"):
            print("ERR", r)
    rows = [r for r in rows if not r.get("err")]
    print("%-5s %-4s %-7s %-4s %7s %10s %10s %8s %8s %8s %8s"
          % ("kind", "n", "gap", "s", "occ2", "gmin", "width", "ratio", "in_fro", "x_fro", "sh_in"))
    for r in sorted(rows, key=lambda z: (z["kind"], z["n"], z["gap"], z["s"])):
        print("%-5s %-4d %-8.2e %-4d %7.3f %10.3e %10.3e %8.3e %8s %8s %8.3f"
              % (r["kind"], r["n"], r["gap"], r["s"], r["occ2"], r["gmin"], r["width"],
                 r["ratio"], ("%.2e" % r["intra"]["fro"]) if "intra" in r else "-",
                 ("%.2e" % r["inter"]["fro"]) if "inter" in r else "-",
                 r.get("sh_intra", float("nan"))), flush=True)
    (S.LOG / "ortho_ntrend.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
