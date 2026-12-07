#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：n=200 双簇谱下 V^T V - I 的**簇内 / 簇间**分布。

只读 kernel（var_orig），不改算术。
簇定义：fam_clusters(n=200, kmax=2, bal) 的谱是
    d[0:100]  = -1 + gap*arange(100)      -> 升序后索引 0..99
    d[100:200]= +1 + gap*arange(100)      -> 升序后索引 100..199
judge 按升序 lambda 对齐 V 的列，所以「簇内对」= 两列索引同时落在 [0,99] 或 [100,199]。
"""
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402


def split_stats(V, n, bounds):
    """bounds: 簇的列索引边界，如 [0,100,200]。返回簇内/簇间分解。"""
    V = np.asarray(V, np.float64)
    if V.ndim == 3:
        V = V[0]
    G = V.T @ V - np.eye(n)
    iu = np.triu_indices(n, 1)
    ii, jj = iu[0], iu[1]
    A = np.abs(G[ii, jj])
    k = np.zeros(n, np.int64)
    for c in range(len(bounds) - 1):
        k[bounds[c]:bounds[c + 1]] = c
    intra = (k[ii] == k[jj])
    out = {}
    for name, m in (("intra", intra), ("inter", ~intra)):
        a = A[m]
        out[name] = dict(
            n_pair=int(a.size),
            n_gt5e7=int((a > 5e-7).sum()),
            n_gt1e6=int((a > 1e-6).sum()),
            mean=float(a.mean()),
            rms=float(np.sqrt((a * a).mean())),
            fro2=float((a * a).sum()),
            max=float(a.max()),
        )
    tot = out["intra"]["fro2"] + out["inter"]["fro2"]
    out["fro2_total"] = tot
    out["share_intra"] = out["intra"]["fro2"] / tot
    out["share_inter"] = out["inter"]["fro2"] / tot
    out["share_intra_cnt"] = out["intra"]["n_gt5e7"] / max(out["intra"]["n_gt5e7"] + out["inter"]["n_gt5e7"], 1)
    # 簇内谱：只看 |G| 排序前 40 的元属于哪边
    order = np.argsort(-A)[:40]
    out["top40_intra"] = int(intra[order].sum())
    # 对角元（列范数）
    out["diag_max"] = float(np.abs(np.diag(G)).max())
    return out, G


def main():
    n = 200
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("kernel md5 =", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    rows = []
    for gap in (1e-4, 1.5e-4, 1e-3):
        for s in range(6):
            A = S.fam_clusters(n, 910000 + s, kmax=2, gap=gap, shape="bal")
            r = S.measure(exe, A, 0)
            j, oc = r["j"], r["oc"]
            rg, d = S.realgap(A, 0)
            st, G = split_stats(r["V"], n, [0, 100, 200])
            rec = dict(gap=gap, seed=s, realgap=rg, occ_orth=oc["orth"],
                       lam_occ=oc["lam"], recon_occ=oc["recon"],
                       kmax_out=r["kmax_out"], **st)
            rows.append(rec)
            print("gap=%.1e s=%d rgap=%.3e occ②=%.3f | intra n=%4d/%4d fro=%.3e sh=%.4f | "
                  "inter n=%4d/%4d fro=%.3e sh=%.4f | top40in=%d diag=%.1e"
                  % (gap, s, rg, oc["orth"],
                     st["intra"]["n_gt5e7"], st["intra"]["n_pair"], np.sqrt(st["intra"]["fro2"]),
                     st["share_intra"],
                     st["inter"]["n_gt5e7"], st["inter"]["n_pair"], np.sqrt(st["inter"]["fro2"]),
                     st["share_inter"], st["top40_intra"], st["diag_max"]), flush=True)
    (S.LOG / "ortho_split.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved", S.LOG / "ortho_split.json")


if __name__ == "__main__":
    main()
