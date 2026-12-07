#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：**误差在簇内的「带状 / 逐列」结构**。

决定「能不能只修一部分」：
  (a) 按 |j-k| 分带的 ‖G‖² 占比（带内 = 便宜的带状 GS 能不能抓住大头）
  (b) 逐列误差占比（少数「坏列」是不是承担了大部分误差）
  (c) top-K 对的上界（K = 50/100/200/500/1000/2000 各占多少）
"""
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402


def analyse(V, n, kmax=2):
    V = np.asarray(V, np.float64)
    if V.ndim == 3:
        V = V[0]
    G = V.T @ V - np.eye(n)
    iu = np.triu_indices(n, 1)
    ii, jj = iu[0], iu[1]
    A = np.abs(G[ii, jj])
    b = n // kmax
    bounds = [b * c for c in range(kmax)] + [n]
    blk = np.zeros(n, np.int64)
    for c in range(len(bounds) - 1):
        blk[bounds[c]:bounds[c + 1]] = c
    intra = (blk[ii] == blk[jj])
    A2 = A * A
    tot = float(A2[intra].sum())            # 只用簇内对做归一
    d = np.abs(jj - ii)
    bands = [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, n)]
    band_share = {}
    for lo, hi in bands:
        m = intra & (d >= lo) & (d <= hi)
        band_share["%d-%d" % (lo, hi)] = float(A2[m].sum() / tot)
    # 累计：|j-k| <= B
    cum = {}
    for B in (1, 2, 4, 8, 16, 32, 64, 99):
        m = intra & (d <= B)
        cum["B%d" % B] = float(A2[m].sum() / tot)
    # top-K 对
    order = np.argsort(-A2[intra])
    a2s = A2[intra][order]
    cs = np.cumsum(a2s) / tot
    topk = {("K%d" % K): float(cs[min(K, cs.size) - 1]) for K in (20, 50, 100, 200, 500, 1000, 2000, 4950)}
    # 逐列：col[j] = sum_k G[j,k]^2
    colshare = (G * G).sum(axis=1)
    colshare[bounds[0]:bounds[1]] /= max(1.0, 1.0)
    intra_cols = np.concatenate([np.arange(bounds[c], bounds[c + 1]) for c in range(kmax)])
    cs2 = colshare[intra_cols]
    cs2 = np.sort(cs2)[::-1]
    cumc = np.cumsum(cs2) / cs2.sum()
    colcum = {("C%d" % K): float(cumc[min(K, cumc.size) - 1]) for K in (5, 10, 20, 30, 50, 100, 200)}
    return dict(band=band_share, cum=cum, topk=topk, colcum=colcum,
                fro_intra=float(np.sqrt(tot)), fro_full=float(np.linalg.norm(G)))


def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    rows = []
    for n in (128, 200):
        for s in range(3):
            A = S.fam_clusters(n, 910000 + s, kmax=2, gap=1e-4, shape="bal")
            r = S.measure(exe, A, 0)
            st = analyse(r["V"], n)
            st.update(n=n, s=s, occ2=r["oc"]["orth"])
            rows.append(st)
            print("n=%d s=%d occ2=%.3f fro=%.3e | band=%s" % (n, s, st["occ2"], st["fro_full"],
                  " ".join("%s:%.3f" % (k, v) for k, v in st["band"].items())), flush=True)
            print("   cum=%s" % (" ".join("%s:%.3f" % (k, v) for k, v in st["cum"].items())), flush=True)
            print("   topk=%s" % (" ".join("%s:%.3f" % (k, v) for k, v in st["topk"].items())), flush=True)
            print("   colcum=%s" % (" ".join("%s:%.3f" % (k, v) for k, v in st["colcum"].items())), flush=True)
    (S.LOG / "ortho_band.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
