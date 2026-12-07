#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""py_qr.py — 纯 Python 的 Householder-QR 最小二乘实现（本地算法真值判定）

用途：在花平台额度之前，用 numpy 参考数据（local/numpy_ref.py 产出）对拍，
判定"算法本身"和"目标精度模式"是否可行。

三种精度模式（--dtype）：
  f64  — double 全流程（算法正确性基准；验收 rtol<=1e-10）
  f32  — 每步 float32 舍入 + float32 累加（模拟 NPU 单精度；验收 rtol<=1e-4）
  f32acc64 — 输入输出 float32，但内积用 float64 累加（模拟"双精度累加"路线）

输出：
  每档 shape 的 solution / residuals 相对误差 + PASS/FAIL

用法：
  python py_qr.py                       # 全部档，f64 + f32 + f32acc64
  python py_qr.py --dtype f32 --case G3a
  python py_qr.py --refdir local/ref
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np


# --------------------------------------------------------------------------- #
# Householder QR（列主序消元，同步施加到 B）
# --------------------------------------------------------------------------- #
def _norm(x: np.ndarray, acc: np.dtype) -> np.float64:
    """||x||_2，按 acc 精度累加（先平方和再开方）。"""
    return np.sqrt(np.sum(x * x, dtype=acc))


def householder_lstsq(A: np.ndarray, B: np.ndarray, dtype, acc_dtype=None):
    """min ||A X - B||_F。

    dtype:    工作精度（float32 / float64）
    acc_dtype: 内积累加精度（默认同 dtype）

    返回 (X, residuals)；residuals 为每列平方和，m<=n 时返回 None。
    """
    dtype = np.dtype(dtype)
    acc = np.dtype(acc_dtype or dtype)
    A = np.array(A, dtype=dtype, copy=True)
    B = np.array(B, dtype=dtype, copy=True)
    m, n = A.shape
    k = B.shape[1]

    for j in range(n):
        x = A[j:, j].astype(acc, copy=True)
        nrm = _norm(x, acc)
        alpha = -nrm if x[0] >= 0 else nrm
        v = x.copy()
        v[0] = v[0] - alpha
        vtv = np.sum(v * v, dtype=acc)
        if vtv <= 0:
            continue
        # A[j:, j:] -= beta * v (v^T A)
        wA = (v.astype(acc) @ A[j:, j:].astype(acc)) * (acc.type(2.0) / vtv)
        A[j:, j:] = (A[j:, j:].astype(acc) - np.outer(v, wA)).astype(dtype)
        # B[j:, :] -= beta * v (v^T B)
        wB = (v.astype(acc) @ B[j:, :].astype(acc)) * (acc.type(2.0) / vtv)
        B[j:, :] = (B[j:, :].astype(acc) - np.outer(v, wB)).astype(dtype)

    R = A[:n, :n]
    C = B[:n, :]
    # 回代 R X = C（R 为上三角）
    X = np.zeros((n, k), dtype=dtype)
    for col in range(k):
        for i in range(n - 1, -1, -1):
            s = acc.type(C[i, col])
            for jj in range(i + 1, n):
                s = s - acc.type(R[i, jj]) * acc.type(X[jj, col])
            X[i, col] = (s / acc.type(R[i, i])).astype(dtype)

    residuals = None
    if m > n:
        tail = B[n:, :].astype(acc)
        residuals = np.sum(tail * tail, axis=0, dtype=acc).astype(dtype)
    return X, residuals


# --------------------------------------------------------------------------- #
# 对拍
# --------------------------------------------------------------------------- #
def rel_err(x: np.ndarray, ref: np.ndarray) -> float:
    denom = np.linalg.norm(ref)
    if denom == 0.0:
        return float(np.linalg.norm(x - ref))
    return float(np.linalg.norm(x - ref) / denom)


def run_case(npz_path: pathlib.Path, dtype: str, tol: float):
    data = np.load(npz_path)
    A, B = data["A"], data["B"]
    ref_x, ref_r = data["solution"], data["residuals"]
    batch = A.shape[0]

    acc_map = {"f64": None, "f32": None, "f32acc64": "float64"}
    work = {"f64": "float64", "f32": "float32", "f32acc64": "float32"}[dtype]
    acc = acc_map[dtype]

    worst_x = 0.0
    worst_r = 0.0
    for b in range(batch):
        X, res = householder_lstsq(A[b], B[b], work, acc)
        ex = rel_err(X.astype(np.float64), ref_x[b])
        worst_x = max(worst_x, ex)
        if res is not None:
            er = rel_err(res.astype(np.float64), ref_r[b])
            worst_r = max(worst_r, er)
    ok = worst_x <= tol and worst_r <= tol
    return worst_x, worst_r, ok


def main() -> int:
    here = pathlib.Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--refdir", default=str(here / "ref"))
    ap.add_argument("--dtype", choices=["f64", "f32", "f32acc64", "all"], default="all")
    ap.add_argument("--case", default=None)
    ap.add_argument("--tol-f64", type=float, default=1e-10)
    ap.add_argument("--tol-f32", type=float, default=1e-4)
    args = ap.parse_args()

    manifest = json.loads((pathlib.Path(args.refdir) / "manifest.json").read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if args.case:
        cases = [c for c in cases if c["name"] == args.case]
        if not cases:
            print(f"[ERR] 无此 case: {args.case}")
            return 2

    modes = ["f64", "f32", "f32acc64"] if args.dtype == "all" else [args.dtype]
    all_ok = True
    for mode in modes:
        tol = args.tol_f64 if mode == "f64" else args.tol_f32
        print(f"\n=== dtype={mode}  tol={tol:g} ===")
        print(f"{'case':<12}{'m':>5}{'n':>5}{'k':>4}{'b':>3}  {'err_sol':>11}{'err_res':>11}  verdict")
        for c in cases:
            p = pathlib.Path(args.refdir) / f"{c['name']}.npz"
            ex, er, ok = run_case(p, mode, tol)
            all_ok &= ok
            print(f"{c['name']:<12}{c['m']:>5}{c['n']:>5}{c['k']:>4}{c['batch']:>3}  "
                  f"{ex:>11.3e}{er:>11.3e}  {'PASS' if ok else 'FAIL'}")
    print(f"\n[summary] {'ALL PASS' if all_ok else 'HAS FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
