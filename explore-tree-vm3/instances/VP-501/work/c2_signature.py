#!/usr/bin/env python3
"""VP-501 J4 实验 F：复现平台 c2 的「列均衡前 2306/3072 → 列均衡后 3042/3072」签名。

平台事实（reports/W20-RESULTS-20261019.md §三）：
  c2(total=3072)：无列均衡 V220 = 2306/3072（766 失配）；列均衡 V228 = 3042/3072（30 失配）
  同 shape 的 c8 = 3071/3072（良态数据）⇒ c2 的特异之处是**列尺度病态**，不是 shape。

本实验构造 cond<=1e3 的列尺度病态数据：A = A_eq @ diag(scale)，scale=10^U(-3,0)，
A_eq 近正交 ⇒ cond(A)≈1e3。ours_eq = 先按列范数归一化求解再还原。
对每个候选 golden 统计 noeq/eq 失配数，看哪一族落在 (766, 30) 附近。

用法: python3 c2_signature.py
输出: c2_signature.json
"""
import json

import numpy as np

from lstsq_impl import CANDIDATES, ours_lstsq

ATOL, RTOL = 1e-4, 1e-4
M, N, K, BATCH = 512, 256, 4, 3


def gen_case(rng, cond_span=3.0):
    m, n, k = M, N, K
    Aeq, _ = np.linalg.qr(rng.standard_normal((m, n)))
    scale = 10.0 ** rng.uniform(-cond_span, 0.0, size=n)
    A = Aeq * scale
    if np.linalg.cond(A) > 1e3:          # 保证 J1 的 cond<=1e3 约束
        A = A / np.linalg.cond(A) * 1e3 * 0.99
    return A, rng.standard_normal((m, k)), scale


def counts(A, B, cand_fn, eq):
    if eq:
        sc = np.linalg.norm(A, axis=0)
        Ae = (A / sc).astype(np.float64)
        o = ours_lstsq(Ae, B, with_residuals=False)[0].astype(np.float64) / sc[:, None]
    else:
        o = ours_lstsq(A, B, with_residuals=False)[0].astype(np.float64)
    g = cand_fn(A, B).astype(np.float64)
    ratio = np.abs(o - g) / (ATOL + RTOL * np.abs(g))
    return int((ratio > 1).sum()), ratio.size, float(ratio.max())


def main():
    rows = []
    for seed in (1, 20261017, 42):
        rng = np.random.default_rng(seed * 7 + 501)
        As, Bs = [], []
        conds = []
        for b in range(BATCH):
            A, B, sc = gen_case(rng)
            As.append(A); Bs.append(B)
            conds.append(float(np.linalg.cond(A)))
        row = dict(seed=seed, cond_max=max(conds), total=N * K * BATCH)
        for nm, fn in CANDIDATES.items():
            ne, tot, mr_ne = 0, 0, 0.0
            eqs, _, mr_eq = 0, 0, 0.0
            for b in range(BATCH):
                c1, t, r1 = counts(As[b], Bs[b], fn, eq=False)
                c2, _, r2 = counts(As[b], Bs[b], fn, eq=True)
                ne += c1; eqs += c2; tot += t
                mr_ne = max(mr_ne, r1); mr_eq = max(mr_eq, r2)
            row[nm] = dict(noeq_bad=ne, eq_bad=eqs, total=tot,
                           noeq_max_ratio=mr_ne, eq_max_ratio=mr_eq)
        rows.append(row)
        print(f"seed={seed} cond_max={row['cond_max']:.0f} total={row['total']} " + " ".join(
            f"{nm.split('_')[0]}:{row[nm]['noeq_bad']}->{row[nm]['eq_bad']}"
            for nm in CANDIDATES))
    plat = dict(c2_noeq_bad=766, c2_eq_bad=30, c2_total=3072, c8_bad=1)
    print(f"\n平台 c2: {plat['c2_noeq_bad']} 失配 -> 列均衡后 {plat['c2_eq_bad']} 失配 "
          f"(total={plat['c2_total']})；平台 c8(同 shape,良态) = {plat['c8_bad']} 失配")
    # 距离平台签名的相对误差
    print("\n== 与平台 (766,30) 的相对偏差 ==")
    for nm in CANDIDATES:
        d = [abs(r[nm]["noeq_bad"] - 766) / 766 + abs(r[nm]["eq_bad"] - 30) / 30 for r in rows]
        print(f"{nm:32s} mean_rel_dist={np.mean(d):.3f}  "
              f"noeq={[r[nm]['noeq_bad'] for r in rows]} eq={[r[nm]['eq_bad'] for r in rows]}")
    json.dump(dict(platform=plat, rows=rows), open("c2_signature.json", "w"), indent=1)
    print("\nwrote c2_signature.json")


if __name__ == "__main__":
    main()
