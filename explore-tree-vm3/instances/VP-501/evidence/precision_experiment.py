#!/usr/bin/env python3
"""VP-501 J4 核心实验：golden 族判定（"加精度是否变差" + total-1 签名复现）。

对每个候选 golden G，比较两个 ours 变体:
  OURS_COMP = kernel v13-mixguard（tsum_add 补偿）
  OURS_NC   = 同一循环顺序但点积/范数无补偿（= "纯 f32 顺序实现"）
判据（可证伪）:
  若 G 属于 f32-无补偿族，则 max_ratio(OURS_COMP, G) > max_ratio(OURS_NC, G)（加精度变差）
  若 G 属于 f64 高精度族， 则 max_ratio(OURS_COMP, G) < max_ratio(OURS_NC, G)（加精度变好）
同时统计 n_bad 与「只有 nk-1 超容差」(total-1 签名) 的组数。

用法: python3 precision_experiment.py
输出: precision_table.json
"""
import json

import numpy as np

from lstsq_impl import CANDIDATES, ours_lstsq

ATOL, RTOL = 1e-4, 1e-4
SHAPES = [("t64", 32, 16, 4, 1), ("t512", 64, 32, 8, 2), ("t3072", 512, 256, 4, 3),
          ("t45", 30, 15, 3, 1), ("t300", 100, 50, 3, 2), ("t2400", 300, 200, 4, 3)]


def gen_A(rng, m, n, cond_max):
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = 10.0 ** rng.uniform(-np.log10(cond_max), 0.0, size=n)
    return (U * s) @ V.T


def gen_data(cond_max, seed=1):
    out = []
    for sid, m, n, k, batch in SHAPES:
        rng = np.random.default_rng(seed * 1000 + int(cond_max * 10) + m)
        As = [gen_A(rng, m, n, cond_max) for _ in range(batch)]
        Bs = [rng.standard_normal((m, k)) for _ in range(batch)]
        out.append((f"{sid}_c{cond_max:g}_s{seed}", sid, m, n, k, batch, As, Bs))
    return out


def eval_pair(As, Bs, n, k, cand_fn, comp):
    """返回 (max_ratio, n_bad, n_bad_excl_nk1, total)"""
    maxr = 0.0
    bad = 0
    bad_excl = 0
    total = 0
    for b in range(len(As)):
        g = cand_fn(As[b], Bs[b]).astype(np.float64)
        o = ours_lstsq(As[b], Bs[b], with_residuals=False, compensated=comp)[0].astype(np.float64)
        ratio = np.abs(o - g) / (ATOL + RTOL * np.abs(g))
        maxr = max(maxr, float(ratio.max()))
        msk = ratio > 1.0
        bad += int(msk.sum())
        total += msk.size
        msk2 = msk.copy()
        msk2[-1, -1] = False
        bad_excl += int(msk2.sum())
    return maxr, bad, bad_excl, total


def main():
    data = []
    for cm in (1e3, 1e2, 1e1):
        data += gen_data(cm)
    rows = []
    for key, sid, m, n, k, batch, As, Bs in data:
        row = dict(key=key, sid=sid, total=n * k * batch,
                   m=m, n=n, k=k, batch=batch)
        row["cond_max"] = float(str(key).split("_c")[-1].split("_")[0])
        for name, fn in CANDIDATES.items():
            rc, bc, bce, tot = eval_pair(As, Bs, n, k, fn, comp=True)
            rn, bn, bne, _ = eval_pair(As, Bs, n, k, fn, comp=False)
            row[name] = dict(comp_max_ratio=rc, comp_bad=bc, comp_bad_excl_nk1=bce,
                             nc_max_ratio=rn, nc_bad=bn, nc_bad_excl_nk1=bne,
                             delta=rc - rn, total=tot)
        rows.append(row)
        print(f"{key:26s} total={row['total']:5d} " + " ".join(
            f"{nm.split('_')[0]}:C{row[nm]['comp_bad']}/N{row[nm]['nc_bad']}"
            f"({'BAD' if row[nm]['delta']>0 else 'good'})" for nm in CANDIDATES))
    json.dump(dict(tolerance=dict(atol=ATOL, rtol=RTOL), rows=rows),
              open("precision_table.json", "w"), indent=1)
    # 汇总：每个候选在 cond=1e3 上 delta 的符号计数
    print("\n== delta=comp_max_ratio-nc_max_ratio 符号统计（cond=1e3 的 6 组）==")
    agg = {}
    for r in rows:
        if r["cond_max"] != 1e3:
            continue
        for nm in CANDIDATES:
            a = agg.setdefault(nm, dict(pos=0, neg=0, zero=0, dsum=0.0, cbad=0, nbad=0))
            d = r[nm]["delta"]
            a["pos" if d > 1e-9 else ("neg" if d < -1e-9 else "zero")] += 1
            a["dsum"] += d
            a["cbad"] += r[nm]["comp_bad"]
            a["nbad"] += r[nm]["nc_bad"]
    for nm, a in agg.items():
        print(f"{nm:32s} delta>0:{a['pos']} delta<0:{a['neg']} ==0:{a['zero']} "
              f"sum_delta={a['dsum']:+.3f} bad(comp)={a['cbad']} bad(nc)={a['nbad']}")
    json.dump(agg, open("precision_agg.json", "w"), indent=1)


if __name__ == "__main__":
    main()
