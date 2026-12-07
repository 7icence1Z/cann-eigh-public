#!/usr/bin/env python3
"""W571y_JUDGE_DATA_RISK §4/§5 用：n=200 双簇谱下 V^T V - I 的**逐元素分布**，
以及「抽 8 对列做点积」这种廉价自检的**检出概率**。

只读 kernel（var_orig），不改算术。
"""
import json
import sys

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402


def gram_stats(V, n):
    V = np.asarray(V, np.float64)
    if V.ndim == 3:
        V = V[0]
    G = V.T @ V - np.eye(n)
    iu = np.triu_indices(n, 1)
    off = np.abs(G[iu])
    diag = np.abs(np.diag(G))
    return dict(
        fro=float(np.linalg.norm(G)),
        off_med=float(np.median(off)),
        off_p90=float(np.percentile(off, 90)),
        off_p99=float(np.percentile(off, 99)),
        off_max=float(off.max()),
        off_n_gt_5e7=int((off > 5e-7).sum()),
        off_n_gt_1e6=int((off > 1e-6).sum()),
        off_total=int(off.size),
        diag_max=float(diag.max()),
        diag_med=float(np.median(diag)),
        # 逐元素符号与位置：最差的 5 个 (i,j,val)
        worst=[[int(iu[0][k]), int(iu[1][k]), float(G[iu][k])]
               for k in np.argsort(-off)[:5]],
    ), G


def f32_dots(G, pairs):
    """用 float32 重算这些列对的点积（近似 kernel 里 ReduceSum 的结果）。"""
    return np.array([abs(np.float32(G[i, j]) + np.float32(1.0)) - 1.0
                     for i, j in pairs], dtype=np.float64)


def sample_detect(V, G, k=8, thr=1e-6, trials=2000, seed=0):
    """模拟 C1：随机抽 k 对列，f32 算点积，|dot|>thr 则报警。返回命中率。"""
    V32 = np.asarray(V, np.float32)
    if V32.ndim == 3:
        V32 = V32[0]
    n = V32.shape[1]
    rng = np.random.default_rng(seed)
    hit = 0
    vals = []
    for _ in range(trials):
        ii = rng.integers(0, n, k)
        jj = rng.integers(0, n, k)
        d = np.abs(np.einsum('ik,ik->k', V32[:, ii], V32[:, jj]))
        vals.append(d.max())
        if d.max() > thr:
            hit += 1
    return hit / trials, float(np.median(vals)), float(np.percentile(vals, 95))


def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    print("kernel md5 =", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"))
    rows = []
    for gap in (1e-3, 1e-4):
        for s in range(6):
            A = S.fam_clusters(200, 910000 + s, kmax=2, gap=gap, shape="bal")
            r = S.measure(exe, A, 0)
            j, oc = r["j"], r["oc"]
            st, G = gram_stats(r["V"], 200)
            p8, med8, p95_8 = sample_detect(r["V"], G, k=8, thr=1e-6)
            p8b, _, _ = sample_detect(r["V"], G, k=8, thr=5e-7)
            rec = dict(gap=gap, seed=s, orth=j["orth"], occ_orth=oc["orth"],
                       lam=j["lam"], recon=j["recon"], kmax_out=r["kmax_out"],
                       p8_1e6=p8, p8_5e7=p8b, max8_med=med8, max8_p95=p95_8, **st)
            rows.append(rec)
            print("gap=%.0e s=%d  occ②=%7.4f fro=%9.3e off_med=%8.2e off_p99=%8.2e "
                  "off_max=%8.2e n>5e-7=%5d/%5d diag_max=%8.2e P8(1e-6)=%.3f P8(5e-7)=%.3f"
                  % (gap, s, oc["orth"], st["fro"], st["off_med"], st["off_p99"],
                     st["off_max"], st["off_n_gt_5e7"], st["off_total"],
                     st["diag_max"], p8, p8b), flush=True)
    (S.LOG / "gram_probe.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved", S.LOG / "gram_probe.json")


if __name__ == "__main__":
    main()
