# -*- coding: utf-8 -*-
"""逐 case ‖ΔP‖_F（特征向量矩阵与 numpy eigh 参考之差，逐列符号归一后）。
用法: py -3 dp.py --variant <op_kernel 绝对路径> [--suite]
"""
import importlib.util, struct, sys, tempfile
from pathlib import Path
import numpy as np

_spec = importlib.util.spec_from_file_location("hsrun", str(Path(__file__).with_name("run.py")))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def dP_of(A, W, V):
    n, batch = A.shape[1], A.shape[0]
    worst = 0.0
    for b in range(batch):
        lam, U = np.linalg.eigh(A[b].astype(np.float64))
        w, Q = W[b].astype(np.float64), V[b].astype(np.float64)
        if not (np.isfinite(w).all() and np.isfinite(Q).all()):
            return float("nan")
        Qs = Q.copy()
        for j in range(n):
            if float(np.dot(Qs[:, j], U[:, j])) < 0:
                Qs[:, j] = -Qs[:, j]
        worst = max(worst, float(np.linalg.norm(Qs - U)))
    return worst


def main():
    vdir = Path(sys.argv[sys.argv.index("--variant") + 1])
    todo = R.CASES if "--suite" in sys.argv else [(1, int(sys.argv[sys.argv.index("--n") + 1]), 1, 0)]
    tmp = Path(tempfile.gettempdir()) / "hostsim_dp.bin"
    print(f"{'tc':>3} {'n':>4} {'bt':>3} {'uplo':>4} | {'dP_F':>10} {'lam_err':>10} {'orth':>10} {'recon':>10}")
    print("-" * 74)
    for tc, n, batch, uplo in todo:
        ok, msg = R.build_and_run(vdir, n, batch, uplo, 0, 12345, tmp, 1)
        if not ok:
            print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | 构建/运行失败: {msg[:80]}")
            continue
        n2, b2, A, W, V = R.load_out(tmp)
        pr_raw, pr_sign, lam_err, orth, recon, fin, worst = R.score(A, W, V, n2, b2)
        print(f"{tc:>3} {n:>4} {batch:>3} {uplo:>4} | {dP_of(A, W, V):>10.2e} "
              f"{lam_err:>10.2e} {orth:>10.2e} {recon:>10.2e}")


main()
