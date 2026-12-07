#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""numpy_ref.py — lstsq 的 numpy 参考数据生成器（ground truth）

题面契约（notes/启动与testcase探测-20261017.md）：
  输入 A: [..., m, n]（m>=n）、B: [..., m, k]
  输出 solution: [..., n, k]、residuals: [..., k]（m>n 时；m=n 时为空张量）
  residuals = 每列 ||A x - b||_2^2 的平方和（与 numpy.linalg.lstsq 一致，不开方）
  driver 固定 'gels' ⇒ Householder QR + 三角回代
  精度：solution / residuals 均 atol<=1e-4, rtol<=1e-4；A 列满秩，cond2<=1e3

用法：
  python numpy_ref.py                    # 默认生成到 local/ref/
  python numpy_ref.py --outdir /tmp/x    # 指定输出目录
  python numpy_ref.py --list             # 只列 shape 表
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

# --------------------------------------------------------------------------- #
# shape 表：平台 5 档（由提交 time 标定推断）+ 4 类边界
# name, m, n, k, batch, cond
# --------------------------------------------------------------------------- #
SHAPES = [
    # —— 平台 5 档（time 标定 work≈m·n·batch）——
    ("G1", 32, 16, 4, 1, 1e2),
    ("G2b", 128, 64, 4, 1, 1e2),
    ("G2a", 192, 96, 4, 1, 1e2),
    ("G3b", 512, 256, 4, 1, 1e2),
    ("G3a", 768, 384, 4, 1, 1e2),
    # —— 边界 ——
    ("B_square", 64, 64, 4, 1, 1e2),   # m=n（residuals 为空）
    ("B_n1", 64, 1, 4, 1, 1e1),        # n=1
    ("B_k1", 96, 48, 1, 1, 1e2),       # k=1
    ("B_batch3", 64, 32, 4, 3, 1e2),   # batch>1
    ("B_k64", 128, 64, 64, 1, 1e2),    # k=64 上界
    ("B_cond1e3", 128, 64, 4, 1, 1e3), # 条件数上界
    ("B_m1n1", 1, 1, 1, 1, 1e0),       # 最小规模
]


def make_matrix(rng: np.random.Generator, m: int, n: int, cond: float) -> np.ndarray:
    """构造列满秩、cond2 == cond 的 m×n 矩阵（f64）。"""
    if n == 1:
        return rng.standard_normal((m, 1))
    q1, _ = np.linalg.qr(rng.standard_normal((m, n)))
    q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.logspace(0.0, -np.log10(cond), n)
    return (q1 * s) @ q2.T


def gen_case(name: str, m: int, n: int, k: int, batch: int, cond: float, seed: int):
    rng = np.random.default_rng(seed)
    A = np.empty((batch, m, n), dtype=np.float64)
    B = np.empty((batch, m, k), dtype=np.float64)
    for b in range(batch):
        A[b] = make_matrix(rng, m, n, cond)
        B[b] = rng.standard_normal((m, k))

    sol = np.empty((batch, n, k), dtype=np.float64)
    res = np.empty((batch, k), dtype=np.float64)
    for b in range(batch):
        x, residuals, rank, sv = np.linalg.lstsq(A[b], B[b], rcond=None)
        if rank != n:
            raise RuntimeError(f"{name}: rank={rank} != n={n}（构造失败）")
        sol[b] = x
        if m > n:
            # numpy 返回 sum of squared residuals
            res[b] = residuals if residuals.size else (A[b] @ x - B[b]) ** 2
        else:
            res[b] = 0.0
    cond_act = np.linalg.cond(A[0])
    return A, B, sol, res, cond_act


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(pathlib.Path(__file__).resolve().parent / "ref"))
    ap.add_argument("--seed", type=int, default=20261017)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print(f"{'name':<12}{'m':>6}{'n':>6}{'k':>5}{'batch':>7}{'cond':>9}")
        for s in SHAPES:
            print(f"{s[0]:<12}{s[1]:>6}{s[2]:>6}{s[3]:>5}{s[4]:>7}{s[5]:>9.0e}")
        return 0

    out = pathlib.Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "cases": []}

    for i, (name, m, n, k, batch, cond) in enumerate(SHAPES):
        seed = args.seed + i
        A, B, sol, res, cond_act = gen_case(name, m, n, k, batch, cond, seed)
        np.savez_compressed(out / f"{name}.npz", A=A, B=B, solution=sol, residuals=res)
        manifest["cases"].append({
            "name": name, "m": m, "n": n, "k": k, "batch": batch,
            "cond_target": cond, "cond_actual": float(cond_act),
            "seed": seed, "dtype": "float64",
            "residuals_shape": list(res.shape) if m > n else [],
            "has_residuals": bool(m > n),
        })
        rn = float(np.linalg.norm(res)) if m > n else 0.0
        print(f"[ok] {name:<12} m={m:<5}n={n:<5}k={k:<4}batch={batch:<3} "
              f"cond={cond_act:8.2f}  |res|={rn:.6e}")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"\n[done] {len(SHAPES)} 档 → {out}  (manifest.json)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
