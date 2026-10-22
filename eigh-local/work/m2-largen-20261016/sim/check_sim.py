#!/usr/bin/env python3
"""对拍 CPU 仿真输出 vs numpy.linalg.eigh（= 平台 golden 口径）。

判据（与官方同族 verify_utils 一致）：
  close = np.isclose(mine, golden, rtol=5e-3, atol=5e-3)
  error_ratio = mismatch.size / golden.size     通过要求 error_ratio <= 1e-4

用法： python3 work/dstedc/sim/check_sim.py <sim_out.txt>
"""
import sys

import numpy as np

RTOL = ATOL = 5e-3
THRESH = 1e-4


def main(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    print(f"n={n} batch={batch} uplo={uplo} seed={int(seed)}")
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)  # 行主序 Q[row][col]
        Vm = V  # kernel 输出即行主序（已由 diag_layout.py 实证）

        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

        mism = ~np.isclose(Vm, Q, rtol=RTOL, atol=ATOL)
        er = mism.sum() / Q.size
        mism_w = ~np.isclose(w, lam, rtol=RTOL, atol=ATOL)
        erw = mism_w.sum() / lam.size

        # 逐列符号一致性（诊断用）
        flip = 0
        for j in range(n):
            if np.dot(Vm[:, j], Q[:, j]) < 0:
                flip += 1
        lam_rel = np.max(np.abs(w - lam) / np.maximum(np.abs(lam), 1e-30))
        print(f"  [batch {b}] pr_V={1 - er:.6f} mism={mism.sum()}/{Q.size} "
              f"err_ratio={er:.3e} | pr_w={1 - erw:.6f} | 反号列={flip}/{n} | λ_relmax={lam_rel:.3e}")
        ok = (er <= THRESH) and (erw <= THRESH)
        print(f"  [batch {b}] {'PASS' if ok else 'FAIL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
