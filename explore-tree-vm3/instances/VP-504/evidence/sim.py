#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sim.py — VP-504: c2 残余元素定位 + 修正草案（零额度，纯 numpy 数值复刻）

复刻对象 = W20-V228 kernel（work/W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp）：
  1) 列均衡：s_j = max_i |A_ij|(f32)，A_s[:,j] = A[:,j] * inv(s_j)（f32 乘逆）
  2) Householder QR（f32）：nrm=sqrt(sum a_i^2)；alpha=(a0>=0?-nrm:nrm)；v 单位化；
     w=2(v_hat·x)；x -= v_hat*w；对角写 alpha
  3) 回代（f32）：R y = C，jj = n-1..0：y_jj = X_jj/R_jj；X_i -= R_ij*y_jj (i<jj)
  4) 反缩放：x_ij = y_ij * inv(s_i)（f32）
  5) 末元素置 0：solution[n*k-1] = 0（W20-V228 lastslot）

【f32 语义近似】kernel 用 tsum_add(TwoSum 补偿)求内积 => 内积≈精确和只舍入一次。
本 sim 用「f32 乘积 + f64 精确和 + 一次 f32 舍入」模拟该语义（比顺序 f32 累加更接近 kernel）。

变体：
  backsub = axpy    —— kernel 现状（jj 降序、逐次从 X 减 R_ij*y_jj）
  backsub = dotdesc —— 逐行点积、j' 降序（与 axpy 逐位等价 => 证明"只改循环顺序"是 no-op）
  backsub = dotasc  —— 逐行点积、j' 升序（行主序回代候选 = J3b）
  refine  = 0/1     —— 回代后一次残差校正 y += R^{-1}(C - R y)（J3a）

golden：对原始 A,B（f32->f64）做 np.linalg.lstsq（f64）。
超容差判据（题面 atol=rtol=1e-4）：|x - x_g| > 1e-4 + 1e-4*|x_g|
"""
from __future__ import annotations

import argparse
import json
import pathlib
import time

import numpy as np

F = np.float32
ATOL = 1e-4
RTOL = 1e-4


def exact_sum_f32(x: np.ndarray) -> np.float32:
    """f32 数组"精确和只舍入一次"——等价 kernel 的 tsum_add 补偿求和。"""
    return F(np.float64(x).sum())


def make_case(m: int, n: int, k: int, cond: float, seed: int):
    rng = np.random.default_rng(seed)
    if n == 1:
        A = rng.standard_normal((m, 1))
    else:
        q1, _ = np.linalg.qr(rng.standard_normal((m, n)))
        q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = np.logspace(0.0, -np.log10(cond), n)
        A = (q1 * s) @ q2.T
    B = rng.standard_normal((m, k))
    return A.astype(F), B.astype(F)


def golden(A, B):
    xg, *_ = np.linalg.lstsq(A.astype(np.float64), B.astype(np.float64), rcond=None)
    return xg


def colscale(A):
    s = np.max(np.abs(A), axis=0).astype(F)
    inv = np.where(s > F(1e-30), F(1.0) / s, F(1e30)).astype(F)
    As = (A * inv[None, :]).astype(F)
    return As, s, inv


def qr_f32(As, B):
    A = np.array(As, dtype=F, copy=True)
    Cb = np.array(B, dtype=F, copy=True)
    m, n = A.shape
    for j in range(n):
        col = A[j:, j].astype(F)
        nrm = F(np.sqrt(np.float64(exact_sum_f32((col * col).astype(F)))))
        a0 = col[0]
        alpha = F(-nrm) if a0 >= F(0.0) else nrm
        v = col.copy()
        v[0] = F(a0 - alpha)
        vtv = exact_sum_f32((v * v).astype(F))
        if vtv > F(0.0):
            nv = F(np.sqrt(np.float64(vtv)))
            invv = F(F(1.0) / nv) if nv > F(0.0) else F(0.0)
            v = (v * invv).astype(F)
            if j + 1 < n:
                seg = A[j:, j + 1:]
                wA = np.array([exact_sum_f32((seg[:, c] * v).astype(F)) for c in range(seg.shape[1])], dtype=F)
                wA = (F(2.0) * wA).astype(F)
                A[j:, j + 1:] = (seg - (v[:, None] * wA[None, :]).astype(F)).astype(F)
            wB = np.array([exact_sum_f32((Cb[j:, c] * v).astype(F)) for c in range(Cb.shape[1])], dtype=F)
            wB = (F(2.0) * wB).astype(F)
            Cb[j:, :] = (Cb[j:, :] - (v[:, None] * wB[None, :]).astype(F)).astype(F)
        A[j, j] = alpha
    return A[:n, :n].copy(), Cb[:n, :].copy()


def backsub(R, C, mode="axpy"):
    n, k = C.shape
    if mode == "axpy":
        x = np.array(C, dtype=F, copy=True)
        for jj in range(n - 1, -1, -1):
            d = R[jj, jj]
            xj = (x[jj, :] / d).astype(F) if d != F(0.0) else np.zeros(k, dtype=F)
            x[jj, :] = xj
            if jj > 0:
                x[:jj, :] = (x[:jj, :] - (R[:jj, jj][:, None] * xj[None, :]).astype(F)).astype(F)
        return x
    if mode in ("dotdesc", "dotasc"):
        x = np.zeros((n, k), dtype=F)
        for i in range(n - 1, -1, -1):
            s = np.array(C[i, :], dtype=F, copy=True)
            order = range(n - 1, i, -1) if mode == "dotdesc" else range(i + 1, n)
            for jp in order:
                s = (s - (R[i, jp] * x[jp, :]).astype(F)).astype(F)
            d = R[i, i]
            x[i, :] = (s / d).astype(F) if d != F(0.0) else np.zeros(k, dtype=F)
        return x
    raise ValueError(mode)


def resid_corr(R, C, y, mode="axpy"):
    n, k = C.shape
    r = np.zeros((n, k), dtype=F)
    for i in range(n):
        for c in range(k):
            rr = (R[i, i:] * y[i:, c]).astype(F)
            r[i, c] = F(C[i, c] - exact_sum_f32(rr))
    dy = backsub(R, r, mode)
    return (y + dy).astype(F)


def analyze(x, xg, n, k, lastslot_zero):
    err = np.abs(x.astype(np.float64) - xg)
    tol = ATOL + RTOL * np.abs(xg)
    bad = err > tol
    margin = err / tol
    idx = [(int(i), int(c), float(err[i, c]), float(margin[i, c])) for i, c in zip(*np.nonzero(bad))]
    rows = np.nonzero(bad)[0]
    cols = np.nonzero(bad)[1]
    tail10 = [int(i) for i in rows if i >= n - 10]
    return {
        "bad": int(bad.sum()),
        "bad_excl_lastslot": int(bad.sum()) - (1 if (lastslot_zero and bad[n - 1, k - 1]) else 0),
        "bad_elems": idx[:5000],
        "row_hist": {int(r): int((rows == r).sum()) for r in np.unique(rows)},
        "col_hist": {int(c): int((cols == c).sum()) for c in np.unique(cols)},
        "bad_rows_unique": int(len(np.unique(rows))),
        "bad_cols_unique": int(len(np.unique(cols))),
        "n_last10_rows": len(tail10),
        "frac_last10_rows": float(len(tail10) / max(1, int(bad.sum()))),
        "min_bad_row": int(rows.min()) if rows.size else -1,
        "max_bad_row": int(rows.max()) if rows.size else -1,
        "margin_max": float(margin.max()),
        "lastslot_margin": float(margin[n - 1, k - 1]),
    }


def run_case(m, n, k, cond, seed, bs_mode="axpy", refine=0, lastslot_zero=True):
    A, B = make_case(m, n, k, cond, seed)
    xg = golden(A, B)
    As, s, inv = colscale(A)
    R, C = qr_f32(As, B)
    y = backsub(R, C, bs_mode)
    if refine:
        y = resid_corr(R, C, y, bs_mode)
    x = (y * inv[:, None]).astype(F)
    if lastslot_zero:
        x[n - 1, k - 1] = F(0.0)
    res = analyze(x, xg, n, k, lastslot_zero)
    x2 = (y * inv[:, None]).astype(F)
    res["bad_without_lastslot_zero"] = analyze(x2, xg, n, k, False)["bad"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x6,384x8")
    ap.add_argument("--m-mode", default="auto", choices=["auto", "m1024", "m2n", "mn8", "all"])
    ap.add_argument("--conds", default="1e2,1e3")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--variants", default="axpy,refine,dotasc,dotasc+refine")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for shp in args.shapes.split(","):
        n, k = (int(v) for v in shp.split("x"))
        ms = []
        if args.m_mode in ("auto", "all", "m1024"):
            ms.append(1024)
        if args.m_mode in ("auto", "all", "m2n"):
            ms.append(min(2 * n, 1024))
        if args.m_mode in ("auto", "all", "mn8"):
            ms.append(n + 8)
        for m in sorted(set(ms)):
            for cond in [float(c) for c in args.conds.split(",")]:
                for seed in [int(s) for s in args.seeds.split(",")]:
                    for v in args.variants.split(","):
                        bs, ref = v, 0
                        if "+" in v:
                            bs, r2 = v.split("+")
                            ref = 1 if r2 == "refine" else 0
                        elif v == "refine":
                            bs, ref = "axpy", 1
                        t0 = time.time()
                        res = run_case(m, n, k, cond, seed, bs, ref)
                        res.update({"n": n, "k": k, "m": m, "cond": cond, "seed": seed,
                                    "variant": v, "backsub": bs, "refine": ref,
                                    "n_times_k": n * k, "sec": round(time.time() - t0, 2)})
                        runs.append(res)
                        print(f"[{n}x{k} m={m:<5} cond={cond:<6g} seed={seed} {v:<13}] "
                              f"bad={res['bad']:<4}(excl lastslot {res['bad_excl_lastslot']}) "
                              f"last10row={res['frac_last10_rows']:.2f} "
                              f"rows={res['bad_rows_unique']} cols={res['bad_cols_unique']} "
                              f"margin={res['margin_max']:.2f} {res['sec']}s", flush=True)
                        (out / "residual_map.json").write_text(
                            json.dumps({"runs": runs, "criterion": "|x-xg| > 1e-4 + 1e-4*|xg|",
                                        "golden": "numpy.linalg.lstsq(f64) on original f32 A,B",
                                        "generated": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1),
                            encoding="utf-8")
    print(f"[done] {len(runs)} runs -> {out/'residual_map.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
