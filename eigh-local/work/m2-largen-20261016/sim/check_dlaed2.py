#!/usr/bin/env python3
"""对拍 kernel M1DDlaed2 vs Python 蓝本 dlaed2。输入按 float32 复现。

判据：K 严格相等；D/Q/Z（浮点）相对误差 < 1e-4；INDXQ/INDX/INDXC/INDXP/COLTYP 严格相等。
用法： python3 work/dstedc/sim/check_dlaed2.py <unit_out.txt>
"""
import sys

import numpy as np

sys.path.insert(0, "/home/wzh/go/cannjudge/eigh/work/dstedc")
import dstedc_lapack as DL  # noqa: E402

_r = lambda x: float(x)


def rd(fh):
    return fh.readline().split()


def main(path):
    lines = [l.split() for l in open(path) if l.strip()]
    ci = 0
    cases = 0
    bad = 0
    worst = 0.0
    kbad = 0
    details = []
    while ci < len(lines):
        n, n1 = int(lines[ci][0]), int(lines[ci][1])
        rho = float(np.float32(lines[ci][2])); ci += 1
        D0 = [0.0] + [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        Z0 = [0.0] + [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        iq0 = [0] + [int(x) for x in lines[ci][:n]]; ci += 1
        q0 = [float(np.float32(x)) for x in lines[ci][:n * n]]; ci += 1
        kk = int(lines[ci][0]); rho_o = float(lines[ci][1]); ci += 1
        kd = [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        kq = [float(np.float32(x)) for x in lines[ci][:n * n]]; ci += 1
        kz = [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        kiq = [int(x) for x in lines[ci][:n]]; ci += 1
        kdl = [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        kw = [float(np.float32(x)) for x in lines[ci][:n]]; ci += 1
        kix = [int(x) for x in lines[ci][:n]]; ci += 1
        kixc = [int(x) for x in lines[ci][:n]]; ci += 1
        kixp = [int(x) for x in lines[ci][:n]]; ci += 1
        kct = [int(x) for x in lines[ci][:n]]; ci += 1

        # 蓝本调用
        D = list(D0); Z = list(Z0); INDXQ = list(iq0)
        Q = [[0.0] * (n + 1) for _ in range(n + 1)]
        p = 0
        for i in range(1, n + 1):
            for j in range(1, n + 1):
                Q[i][j] = q0[p]; p += 1
        K, RHO, DLAMBDA, W, Q2, INDX, INDXC, INDXP, COLTYP = DL.dlaed2(n, n1, D, Q, INDXQ, rho, Z, _r)

        cases += 1
        d_err = max(abs(kd[i - 1] - D[i]) / max(abs(D[i]), 1e-30) for i in range(1, n + 1))
        z_err = max(abs(kz[i - 1] - Z[i]) / max(abs(Z[i]), 1e-30) for i in range(1, n + 1))
        q_err = max(abs(kq[(i - 1) * n + j - 1] - Q[i][j]) / max(abs(Q[i][j]), 1e-30)
                    for i in range(1, n + 1) for j in range(1, n + 1))
        m = max(d_err, z_err, q_err)
        int_bad_names = []
        for name, kv, ev in (("INDXQ", kiq, INDXQ), ("INDX", kix, INDX), ("INDXC", kixc, INDXC),
                             ("INDXP", kixp, INDXP)):
            if kv != ev[1:n + 1]:
                int_bad_names.append(name)
        if kct[:4] != [int(x) for x in COLTYP[1:5]]:
            int_bad_names.append(f"COLTYP({kct[:4]}!={COLTYP[1:5]})")
        worst = max(worst, m)
        if kk != K or m > 1e-4 or int_bad_names:
            bad += 1
            if len(details) < 3:
                details.append(f"  n={n} n1={n1} K={kk}(blue {K}) d={d_err:.2e} z={z_err:.2e} "
                               f"q={q_err:.2e} int_bad={int_bad_names}")
                if "INDXC" in int_bad_names:
                    details.append(f"    INDXC_k={kixc}\n    INDXC_b={INDXC[1:n+1]}")
                if "INDXP" in int_bad_names:
                    details.append(f"    INDXP_k={kixp}\n    INDXP_b={INDXP[1:n+1]}")
    print(f"cases={cases} bad={bad} K_mismatch={kbad} worst_float_rel={worst:.3e}")
    for d in details:
        print(d)
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
