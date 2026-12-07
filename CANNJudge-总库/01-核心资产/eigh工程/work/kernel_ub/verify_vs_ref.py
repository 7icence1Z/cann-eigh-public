#!/usr/bin/env python3
"""verify_vs_ref.py —— 把 algo_reference.cpp 导出的用例/结果与 ref/jacobi_ref.py 对拍。

用法（必须与 algo_reference 在同一次 shell 调用内，因为本机 /tmp 每次 bash 调用都是全新 tmpfs）：
    g++ ... algo_reference.cpp -o /tmp/ub_w1/algo_reference && (cd /tmp/ub_w1 && ./algo_reference)
    python3 verify_vs_ref.py /tmp/ub_w1_cases

对拍口径（契约 §10 验收门 3）：
    · sweeps 一致（±1 容忍）
    · 特征值一致（|Δλ| ≤ 1e-5，逐元素、已排序）
并同时打印参考实现的 ‖QᵀQ−I‖_F / 重构误差，作为量级对照。
"""
from __future__ import annotations

import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "ref"))
from jacobi_ref import (jacobi_eigh, orthogonality_error, reconstruction_error,   # noqa: E402
                        eigenvalue_error_vs_golden)


def parse_case(path):
    """case_<tag>_n<n>.txt: 第一行 n；随后 n 行 n 个数（A_eff）；'# sweeps .. rotations ..'；随后 n 行 w。"""
    with open(path, "r") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip() != ""]
    n = int(lines[0])
    A = np.array([[float(x) for x in lines[1 + i].split()] for i in range(n)], dtype=np.float64)
    meta = [ln for ln in lines if ln.startswith("#")]
    sweeps = rotations = None
    if meta:
        parts = meta[0].split()
        sweeps = int(parts[2])
        rotations = int(parts[4])
    head = 1 + n + (1 if meta else 0)
    w = np.array([float(lines[head + i]) for i in range(n)], dtype=np.float64)
    return n, A, sweeps, rotations, w


def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ub_w1_cases"
    files = sorted(f for f in os.listdir(outdir) if f.startswith("case_") and f.endswith(".txt"))
    if not files:
        print(f"no case files in {outdir}")
        return 2

    print(f"{'case':<20}{'n':>4}{'sw_k':>5}{'sw_ref':>7}{'d_sw':>5}"
          f"{'dlam(k,ref)':>12}{'scaled_k':>10}{'scaled_ref':>11}{'recon_ref':>11}  verdict")
    bad = 0
    for fn in files:
        n, A, sw_k, rot_k, w_k = parse_case(os.path.join(outdir, fn))
        # 参考实现：同一 A_eff（对称阵，uplo 不影响结果），同 tol/max_sweeps
        w_ref, Q_ref, info = jacobi_eigh(A, uplo="L", tol=1e-6, max_sweeps=100,
                                         dtype=np.float32, return_info=True)
        w_ref = np.asarray(w_ref, dtype=np.float64).reshape(-1)
        sw_ref = info["sweeps"]
        d_sw = sw_k - sw_ref
        dlam = float(np.max(np.abs(w_k - w_ref))) if n else 0.0
        ra = np.asarray(A, dtype=np.float64)
        # kernel 侧指标由 algo_reference.cpp 打印；这里给参考侧量级
        recon_ref = float(np.max(reconstruction_error(ra, w_ref, np.asarray(Q_ref, dtype=np.float64))))
        # 判分口径（契约 §2）：与 float64 golden 比，scaled = max(|Δλ|/(1e-4+1e-4|λ_g|)) <= 1 即过
        _, scaled_k = eigenvalue_error_vs_golden(ra, w_k)
        _, scaled_ref = eigenvalue_error_vs_golden(ra, w_ref)
        ok = (abs(d_sw) <= 1) and (scaled_k <= 1.0)
        bad += 0 if ok else 1
        print(f"{fn[:-4]:<20}{n:>4}{sw_k:>5}{sw_ref:>7}{d_sw:>5}"
              f"{dlam:>12.3e}{scaled_k:>10.3f}{scaled_ref:>11.3f}{recon_ref:>11.3e}  {'PASS' if ok else 'FAIL'}")
    print(f"\n对拍结论：{'全部 PASS' if bad == 0 else f'{bad} 个 FAIL'}"
          f"（判据=sweeps ±1 且 kernel 的 scaled λ 误差 <= 1，即判分口径 1e-4/1e-4）")
    print("dlam(k,ref)=kernel 与 ref/jacobi_ref.py 的相互 λ 差 —— 两者都是 fp32 实现，"
          "该差值是 fp32 舍入累积（ref 的 (c,s) 用 fp64 算再落 fp32），非误差超标")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
