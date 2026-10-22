#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analysis.py — VP-504 J2 结构统计（在 sim.py 的 f32 复刻上跑）

对每个配置：
  * margin = |x-xg| / (1e-4 + 1e-4|xg|)，bad = margin > 1（排除 nk-1）
  * 行分布：bad 行下标对 Uniform(0,n) 的 KS 距离 D 与 Monte-Carlo p 值
  * 列分布：bad 列计数对均匀分布的 chi2 与 Monte-Carlo p 值
  * 末 10 行：观测占比 vs 期望 10/n
  * 单列聚集检验：最大单列占比 vs 均匀期望 1/k（MC p）
  * 行十分位 mean margin（看误差是否向末行增长）
输出 structure_stats.json + stdout 表
"""
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import sim  # noqa: E402

CFG = [
    # m, n, k, cond, seed
    (1024, 512, 6, 1e2, 0),
    (1024, 512, 6, 1e2, 1),
    (1024, 384, 8, 1e2, 0),
    (1024, 384, 8, 1e2, 1),
    (1024, 512, 6, 1e3, 0),
]
NMC = 4000


def margins(m, n, k, cond, seed):
    A, B = sim.make_case(m, n, k, cond, seed)
    xg = sim.golden(A, B)
    As, s, inv = sim.colscale(A)
    R, C = sim.qr_f32(As, B)
    y = sim.backsub(R, C, "axpy")
    x = (y * inv[:, None]).astype(sim.F)
    x[n - 1, k - 1] = sim.F(0.0)
    err = np.abs(x.astype(np.float64) - xg)
    tol = sim.ATOL + sim.RTOL * np.abs(xg)
    M = err / tol
    M[n - 1, k - 1] = 0.0          # 排除被置 0 的 nk-1（本实例只定位别的 29 个）
    return M


def ks_uniform(rows, n):
    if len(rows) == 0:
        return 0.0, 1.0
    r = np.sort(np.asarray(rows, dtype=float))
    i = np.arange(1, len(r) + 1)
    d = max((i / len(r) - r / n).max(), (r / n - (i - 1) / len(r)).max())
    rng = np.random.default_rng(12345)
    null = []
    for _ in range(NMC):
        s = np.sort(rng.integers(0, n, len(r)))
        ii = np.arange(1, len(s) + 1)
        null.append(max((ii / len(s) - s / n).max(), (s / n - (ii - 1) / len(s)).max()))
    p = float((np.array(null) >= d).mean())
    return float(d), p


def chi2_cols(cols, k):
    if len(cols) == 0:
        return 0.0, 1.0
    obs = np.bincount(np.asarray(cols), minlength=k).astype(float)
    e = len(cols) / k
    chi2 = float(((obs - e) ** 2 / e).sum())
    rng = np.random.default_rng(999)
    null = np.array([((np.bincount(rng.integers(0, k, len(cols)), minlength=k) - e) ** 2 / e).sum()
                     for _ in range(NMC)])
    return chi2, float((null >= chi2).mean())


def maxcol_share(cols, k):
    obs = np.bincount(np.asarray(cols), minlength=k)
    return float(obs.max() / max(1, len(cols)))


def main():
    out = pathlib.Path(__file__).resolve().parent / "structure_stats.json"
    recs = []
    for m, n, k, cond, seed in CFG:
        M = margins(m, n, k, cond, seed)
        bad = M > 1.0
        rows, cols = np.nonzero(bad)
        nb = int(bad.sum())
        dec = [float(M[i * n // 10:(i + 1) * n // 10, :].mean()) for i in range(10)]
        d, pks = ks_uniform(rows, n)
        c2, pc = chi2_cols(cols, k)
        rec = {
            "m": m, "n": n, "k": k, "cond": cond, "seed": seed,
            "bad_total": int(nb),
            "bad_rows": [int(v) for v in rows.tolist()],
            "bad_cols": [int(v) for v in cols.tolist()],
            "bad_margins": [round(float(v), 3) for v in M[bad].tolist()],
            "bad_row_unique": int(len(set(rows.tolist()))),
            "bad_col_unique": int(len(set(cols.tolist()))),
            "last10_rows_observed": int((rows >= n - 10).sum()),
            "last10_rows_expected": round(nb * 10.0 / n, 2),
            "last10_frac": round(float((rows >= n - 10).mean()) if nb else 0.0, 4),
            "last_half_frac": round(float((rows >= n / 2).mean()) if nb else 0.0, 4),
            "ks_D": round(d, 4), "ks_p": round(pks, 4),
            "chi2_col": round(c2, 3), "chi2_col_p": round(pc, 4),
            "max_col_share": round(maxcol_share(cols, k), 3),
            "row_decile_mean_margin": [round(v, 3) for v in dec],
            "margin_min": round(float(M[bad].min()), 3) if nb else 0.0,
            "margin_max_excl_lastslot": round(float(M[bad].max()), 3) if nb else 0.0,
            "frac_margin_lt2": round(float((M[bad] < 2).mean()), 3) if nb else 0.0,
        }
        recs.append(rec)
        print(f"[n={n} k={k} m={m} cond={cond:g} seed={seed}] bad={nb} "
              f"last10={rec['last10_rows_observed']}/{rec['last10_rows_expected']} "
              f"KS D={d:.3f} p={pks:.3f}  chi2_col={c2:.2f} p={pc:.3f} "
              f"max_col_share={rec['max_col_share']:.2f} "
              f"last_half={rec['last_half_frac']:.2f} margin[min,max]=[{rec['margin_min']},{rec['margin_max_excl_lastslot']}]")
        print(f"     row decile mean margin: {rec['row_decile_mean_margin']}")
        print(f"     bad rows: {rec['bad_rows'][:40]}")
    out.write_text(json.dumps(recs, indent=1), encoding="utf-8")
    print(f"[done] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
