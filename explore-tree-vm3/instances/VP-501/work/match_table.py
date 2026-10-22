#!/usr/bin/env python3
"""VP-501 J3/J4: 计算「我们」(OURS=kernel 复刻) 与各候选 golden 的逐元素匹配数。

容差（判据给定）: |x-y| <= 1e-4 + 1e-4*|y|，y=候选 golden 元素。
输出: match_table.json（分组明细 + 按 total 聚合 + 签名检测）

用法: python3 match_table.py matrices.npz [out.json] [--tag main]
"""
import json
import sys

import numpy as np

from lstsq_impl import CANDIDATES, ours_lstsq

ATOL = 1e-4
RTOL = 1e-4


def match_stats(ours, cand):
    """ours/cand: (n,k) f32 -> dict"""
    o = np.asarray(ours, np.float64)
    c = np.asarray(cand, np.float64)
    diff = np.abs(o - c)
    tol = ATOL + RTOL * np.abs(c)
    ok = diff <= tol
    ratio = diff / tol
    bad = np.argwhere(~ok)
    return dict(
        n=int(o.shape[0]), k=int(o.shape[1]),
        match=int(ok.sum()), total=int(ok.size),
        mismatch_idx=[[int(i), int(j)] for i, j in bad],
        max_ratio=float(ratio.max()) if ratio.size else 0.0,
        worst_ratio=float(np.sort(ratio.ravel())[-1]) if ratio.size else 0.0,
        last_elem_ratio=float(ratio[-1, -1]),
        last_elem_match=bool(ok[-1, -1]),
    )


def main(npz="matrices.npz", out="match_table.json", tag="main"):
    z = np.load(npz)
    meta = json.load(open("matrices_meta.json"))
    groups = []
    for mrec in meta:
        key = mrec["key"]
        if mrec["extra"] and tag == "main":
            pass  # extra 组也跑，但标记
        As, Bs = z[key + "_A"], z[key + "_B"]
        total = mrec["total"]
        n, k, batch = mrec["n"], mrec["k"], mrec["batch"]
        per = {name: dict(match=0, total=0, mismatch_idx=[], max_ratio=0.0,
                          last_elem_match=True) for name in CANDIDATES}
        # OURS 逐 batch 计算一次，供所有候选复用
        ours_b = [ours_lstsq(As[b], Bs[b], with_residuals=False)[0] for b in range(batch)]
        for name, fn in CANDIDATES.items():
            for b in range(batch):
                cand = fn(As[b], Bs[b])
                st = match_stats(ours_b[b], cand)
                per[name]["match"] += st["match"]
                per[name]["total"] += st["total"]
                for i, j in st["mismatch_idx"]:
                    per[name]["mismatch_idx"].append([b, i, j])
                per[name]["max_ratio"] = max(per[name]["max_ratio"], st["max_ratio"])
                per[name]["last_elem_match"] &= st["last_elem_match"]
        # 展平 mismatch 到 total 索引（per-batch 布局 idx=b*n*k+i*k+c）
        for name in per:
            per[name]["mismatch_flat"] = sorted(b * n * k + i * k + j
                                                for b, i, j in per[name]["mismatch_idx"])
            per[name]["n_mismatch"] = len(per[name]["mismatch_flat"])
        groups.append(dict(key=key, sid=mrec["sid"], total=total, seed=mrec["seed"],
                           extra=mrec["extra"], m=mrec["m"], n=n, k=k, batch=batch,
                           cond_max=mrec["cond_max"], per_candidate={
                               name: {kk: vv for kk, vv in v.items()
                                      if kk in ("match", "total", "n_mismatch",
                                                "mismatch_flat", "max_ratio",
                                                "last_elem_match")}
                               for name, v in per.items()}))
        names = list(CANDIDATES)
        print(f"{key:14s} total={total:5d} " + " ".join(
            f"{nm.split('_')[0]}:{per[nm]['match']}/{total}" for nm in names))

    # 按 total 聚合
    agg = {}
    for g in groups:
        a = agg.setdefault(str(g["total"]), {nm: [] for nm in CANDIDATES})
        for nm in CANDIDATES:
            a[nm].append(g["per_candidate"][nm]["match"])
    print("\n== aggregate match count (per total, list over seeds) ==")
    for t, a in sorted(agg.items(), key=lambda kv: int(kv[0])):
        print(f"total={t:5s} " + " ".join(f"{nm.split('_')[0]}={a[nm]}" for nm in CANDIDATES))

    result = dict(tag=tag, tolerance={"atol": ATOL, "rtol": RTOL,
                                      "rule": "|ours-cand| <= 1e-4 + 1e-4*|cand|"},
                  ours="kernel v13-mixguard f32 Householder + tsum_add 复刻（lstsq_impl.ours_lstsq）",
                  candidates=list(CANDIDATES), groups=groups, aggregate=agg)
    with open(out, "w") as f:
        json.dump(result, f, indent=1)
    print(f"\nwrote {out} groups={len(groups)}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    tag = "main"
    for a in sys.argv[1:]:
        if a.startswith("--tag="):
            tag = a.split("=", 1)[1]
    main(args[0] if len(args) > 0 else "matrices.npz",
         args[1] if len(args) > 1 else "match_table.json", tag)
