#!/usr/bin/env python3
"""tests/test_eigh.py —— 与 scipy.linalg.eigh 对拍的测试脚手架（CPU，非提交件）
用法：/home/wzh/go/cannjudge/pyvenv/bin/python tests/test_eigh.py
"""
import numpy as np
from scipy.linalg import eigh as golden

TOL = 1e-4

def uplo_complete(A, uplo):
    return (np.tril(A) + np.tril(A, -1).swapaxes(-1, -2)) if uplo == 'L' \
        else (np.triu(A) + np.triu(A, 1).swapaxes(-1, -2))

def check(A, w, V, uplo):
    Ae = uplo_complete(A.astype(np.float64), uplo)
    orth = np.linalg.norm(V.swapaxes(-1, -2) @ V - np.eye(A.shape[-1]), axis=(-2, -1))
    recon = np.linalg.norm(Ae - (V * w) @ V.swapaxes(-1, -2), axis=(-2, -1)) / np.linalg.norm(Ae, axis=(-2, -1))
    lam = np.max(np.abs(np.sort(w, -1) - np.linalg.eigvalsh(Ae)), axis=-1)
    return orth <= TOL, recon <= TOL, lam <= TOL

if __name__ == '__main__':
    print("本脚手架只做判据口径演示；完整泛化用例集见 ../../ref/run_check.py")
    rng = np.random.default_rng(0)
    for n, b in [(8, 4), (33, 2)]:
        B = rng.standard_normal((b, n, n)); A = ((B + B.swapaxes(-1, -2)) / 2).astype(np.float32)
        w, V = golden(A.astype(np.float64))          # golden 只作对照
        ok = check(A, w, V, 'L')
        print(f"n={n} b={b} golden-vs-判据: orth_ok={ok[0]} recon_ok={ok[1]} lam_ok={ok[2]}")
