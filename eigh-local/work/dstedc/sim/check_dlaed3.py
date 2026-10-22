#!/usr/bin/env python3
"""对拍 kernel M1DDlaed3 vs Python 蓝本 dlaed3。输入按 float32 复现。"""
import sys

import numpy as np

sys.path.insert(0, "/home/wzh/go/cannjudge/eigh/work/dstedc")
import dstedc_lapack as DL  # noqa: E402

_r = lambda x: float(x)


def main(path):
    lines = [l.split() for l in open(path) if l.strip()]
    ci = 0
    bad = 0
    cases = 0
    worst_d = worst_q = 0.0
    while ci < len(lines):
        head = lines[ci]; ci += 1
        k, n, n1 = int(head[0]), int(head[1]), int(head[2])
        rho = float(head[3]); ct1, ct2, ct3 = int(head[4]), int(head[5]), int(head[6])
        dl = [0.0] + [float(np.float32(x)) for x in lines[ci]]; ci += 1
        w = [0.0] + [float(np.float32(x)) for x in lines[ci]]; ci += 1
        idx = [0] + [int(x) for x in lines[ci]]; ci += 1
        D = [0.0] + [float(np.float32(x)) for x in lines[ci]]; ci += 1
        n12 = ct1 + ct2; n23 = ct2 + ct3
        q2len = n1 * n12 + (n - n1) * n23 + 4
        q2 = [0.0] + [float(np.float32(x)) for x in lines[ci][:q2len]]; ci += 1
        qflat = [float(np.float32(x)) for x in lines[ci]]; ci += 1
        Q = [[0.0] * (k + 1) for _ in range(n + 1)]
        p = 0
        for i in range(1, n + 1):
            for j in range(1, k + 1):
                Q[i][j] = qflat[p]; p += 1
        kd = [float(np.float32(x)) for x in lines[ci]]; ci += 1
        kq = [float(np.float32(x)) for x in lines[ci]]; ci += 1

        CTOT = [0, ct1, ct2, ct3]
        # 蓝本 Q2 索引 (t-1)*N1 + r（1-based flat）
        Q2 = [0.0] * (n1 * n12 + (n - n1) * n23 + 8)
        for q in range(1, min(len(q2) - 1, len(Q2) - 1) + 1):
            Q2[q] = q2[q]
        DL.dlaed3(k, n, n1, D, Q, rho, dl, Q2, idx, CTOT, w, _r)

        d_err = max(abs(kd[j - 1] - D[j]) / max(abs(D[j]), 1e-30) for j in range(1, k + 1))
        q_err = max(abs(kq[(i - 1) * k + (j - 1)] - Q[i][j]) / max(abs(Q[i][j]), 1e-30)
                    for i in range(1, n + 1) for j in range(1, k + 1))
        worst_d = max(worst_d, d_err); worst_q = max(worst_q, q_err)
        if d_err > 1e-4 or q_err > 1e-4:
            bad += 1
            if bad <= 3:
                print(f"  MISMATCH k={k} n={n} n1={n1} d_err={d_err:.2e} q_err={q_err:.2e}")
        cases += 1
    print(f"cases={cases} mismatches={bad} worst_d_rel={worst_d:.3e} worst_q_rel={worst_q:.3e}")
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
