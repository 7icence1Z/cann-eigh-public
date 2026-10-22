#!/usr/bin/env python3
"""对拍 kernel M1DDlaed1 vs Python 蓝本 dlaed1。"""
import sys

import math

import numpy as np

sys.path.insert(0, "/home/wzh/go/cannjudge/eigh/work/dstedc")
import dstedc_lapack as DL  # noqa: E402

_r = lambda x: float(x)


def main(path):
    lines = [l.split() for l in open(path) if l.strip()]
    ci = 0
    cases = bad = 0
    worst = 0.0
    details = []
    while ci < len(lines):
        n, n1 = int(lines[ci][0]), int(lines[ci][1])
        rho = float(np.float32(lines[ci][2])); ci += 1
        D0 = [0.0] + [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        iq0 = [0] + [int(x) for x in lines[ci][:n]]; ci += 1
        q0 = [float(np.float32(x)) for x in lines[ci][:n * n]]; ci += 1
        rho_o = float(lines[ci][0]); ci += 1
        kd = [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        kq = [float(np.float32(x)) for x in lines[ci][:n * n]]; ci += 1
        kiq = [int(x) for x in lines[ci][:n]]; ci += 1

        D = list(D0); INDXQ = list(iq0)
        Q = [[0.0] * (n + 1) for _ in range(n + 1)]
        p = 0
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                Q[i][j] = q0[p]; p += 1
        DD, QQ, IQ = DL.dlaed1(n, D, Q, INDXQ, rho, n1, _r)

        cases += 1

        def rel(a, b):
            if math.isnan(a) and math.isnan(b):
                return 0.0        # 两者同为 NaN ⇒ 视为一致（随机 Q 造成的病态输入）
            return abs(a - b) / max(abs(b), 1e-30)

        d_err = max(rel(kd[i - 1], DD[i]) for i in range(1, n + 1))
        q_err = max(rel(kq[(i - 1) * n + j - 1], QQ[i][j])
                    for i in range(1, n + 1) for j in range(1, n + 1))
        iq_ok = (kiq == IQ[1:n + 1])
        worst = max(worst, d_err, q_err)
        if d_err > 1e-4 or q_err > 1e-4 or not iq_ok:
            bad += 1
            if len(details) < 3:
                details.append(f"  n={n} n1={n1} d={d_err:.2e} q={q_err:.2e} iq_ok={iq_ok}")
                if not iq_ok:
                    details.append(f"    INDXQ_k={kiq}\n    INDXQ_b={IQ[1:n+1]}")
    print(f"cases={cases} bad={bad} worst_rel={worst:.3e}")
    for d in details:
        print(d)
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
