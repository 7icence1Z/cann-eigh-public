# -*- coding: utf-8 -*-
"""judge.py —— 按「题面原文」的三项指标评测 eigh 变体（取代以前逐元素对拍特征向量的错误做法）。

题面判据（docs/题目原文-eigh-实对称特征分解.md）：
  1) 特征值逐元素   |λ_ours − λ_ref| <= 1e-4 + 1e-4·|λ_ref|
  2) 正交性         ‖QᵀQ − I‖_F <= 1e-4
  3) 重构误差       ‖A_eff − Q diag(λ) Qᵀ‖_F <= 1e-4·‖A_eff‖_F
特征向量的列整体变号**不考核**。A_eff 只由 UPLO 选中的三角补全，另一三角填垃圾。

用法：
    python judge.py <变体目录>                 # 跑 12-tc 形状矩阵（两种 uplo 都测）
    python judge.py <变体目录> --n 200 --b 2 --uplo 0
    python judge.py <变体目录> --families random,cluster,garbage,laplacian,scaled

依赖同目录 run.py（编译 + 运行 + 读输出）。
"""
import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run as R   # noqa: E402

TMP = Path(tempfile.gettempdir())
ATOL = RTOL = 1e-4


# ---------------------------------------------------------------- 数据生成
def make_A(n, family, uplo, seed, garbage=1e6):
    """返回 (A_input(float32, 未选中三角填垃圾), A_eff(float64))"""
    rng = np.random.default_rng(seed)
    if family == "random":
        B = rng.standard_normal((n, n))
        A = B + B.T
    elif family == "cluster":
        # 题面保证的最小间隔：1e-4·‖A‖₂
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-4 * 2.5)
        A = (Q * d) @ Q.T
    elif family == "tight":                     # 比题面保证狠 100×
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        d = np.sort(rng.uniform(0.5, 2.5, n))
        for i in range(1, n, 2):
            d[i] = max(d[i], d[i - 1] + 1e-6 * 2.5)
        A = (Q * d) @ Q.T
    elif family == "laplacian":                 # 题面提到的加权拉普拉斯
        W = rng.uniform(0.1, 1.0, (n, n))
        W = np.triu(W, 1)
        W = W + W.T
        A = np.diag(W.sum(1)) - W
    elif family == "scaled":                    # 大量级
        B = rng.standard_normal((n, n))
        A = (B + B.T) * 1e3
    else:
        raise ValueError(family)
    Ai = A.astype(np.float32)
    Ai = np.tril(Ai) + np.tril(Ai, -1).T        # 先给一个严格对称的合法矩阵
    if uplo == 0:                               # 'L'：上三角填垃圾
        A_in = Ai.astype(np.float32).copy()
        A_in[np.triu_indices(n, 1)] = garbage
        A_eff = np.tril(A_in) + np.tril(A_in, -1).T
    else:                                       # 'U'：下三角填垃圾
        A_in = Ai.astype(np.float32).copy()
        A_in[np.tril_indices(n, -1)] = garbage
        A_eff = np.triu(A_in) + np.triu(A_in, 1).T
    return A_in.astype(np.float32), A_eff.astype(np.float64)


# ---------------------------------------------------------------- 评测
def evaluate(A_eff, W, V):
    n = A_eff.shape[0]
    Wref = np.linalg.eigvalsh(A_eff)
    dW = np.abs(W - Wref)
    lam_ok = dW <= ATOL + RTOL * np.abs(Wref)
    orth = float(np.linalg.norm(V.T @ V - np.eye(n)))
    rec = float(np.linalg.norm(A_eff - (V * W) @ V.T) / (np.linalg.norm(A_eff) + 1e-30))
    return dict(
        n_lam_bad=int((~lam_ok).sum()),
        max_dW=float(dW.max(initial=0.0)),
        orth=orth,
        rec=rec,
        ok=(int((~lam_ok).sum()) == 0 and orth <= 1e-4 and rec <= 1e-4),
    )


def run_one(variant, n, batch, uplo, family, seed, garbage=1e6):
    """返回逐矩阵评测结果列表"""
    A_in, A_eff = make_A(n, family, uplo, seed, garbage)
    batch = max(1, batch)
    # 同一份 A 复制 batch 份（平台也是同 shape 批量；数据不同不影响判据）
    mats = np.repeat(A_in[None, :, :], batch, axis=0).astype(np.float32)
    mf = TMP / "judge_in.bin"
    mats.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    out = TMP / "judge_out.bin"
    ok, msg = R.build_and_run(variant, n, batch, uplo, 9, 0, out, blocks=min(batch, 40))
    if not ok:
        return None, msg
    n2, b, _A, W, V = R.load_out(out)
    res = []
    for k in range(b):
        res.append(evaluate(A_eff, W.reshape(b, n)[k], V.reshape(b, n, n)[k]))
    return res, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--b", type=int, default=1)
    ap.add_argument("--uplo", type=int, default=-1)
    ap.add_argument("--families", default="random,cluster,tight,laplacian,scaled")
    ap.add_argument("--seed", type=int, default=12345)
    a = ap.parse_args()
    v = Path(a.variant)

    if a.n:                      # 单点模式
        plan = [(a.n, a.b, [0, 1] if a.uplo < 0 else [a.uplo])]
    else:                        # 12-tc 形状
        shapes = [(16, 1), (64, 1), (256, 4), (15, 1), (50, 3),
                  (200, 2), (16, 1), (64, 1), (256, 4), (15, 1), (50, 3), (200, 2)]
        plan = [(n, b, [0, 1]) for n, b in shapes]

    fams = a.families.split(",")
    print(f"变体: {v}")
    print(f"{'tc':>3} {'n':>4} {'b':>2} {'U':>2} {'族':<10} "
          f"{'λ坏':>3} {'max|Δλ|':>9} {'‖QtQ-I‖':>9} {'重构':>9}  判定")
    nfail = 0
    ti = 0
    for (n, batch, uplos) in plan:
        ti += 1
        for uplo in uplos:
            for fam in fams:
                res, msg = run_one(v, n, batch, uplo, fam, a.seed)
                if res is None:
                    print(f"{ti:>3} {n:>4} {batch:>2} {uplo:>2} {fam:<10} 运行失败: {msg[:80]}")
                    nfail += 1
                    continue
                worst = max(res, key=lambda r: (r["n_lam_bad"], r["orth"], r["rec"]))
                verdict = "PASS" if all(r["ok"] for r in res) else "*** FAIL ***"
                if verdict != "PASS":
                    nfail += 1
                print(f"{ti:>3} {n:>4} {batch:>2} {uplo:>2} {fam:<10} "
                      f"{worst['n_lam_bad']:>3} {worst['max_dW']:>9.2e} "
                      f"{worst['orth']:>9.2e} {worst['rec']:>9.2e}  {verdict}")
    print(f"\n失败组合: {nfail}")
    return 1 if nfail else 0


if __name__ == "__main__":
    sys.exit(main())
