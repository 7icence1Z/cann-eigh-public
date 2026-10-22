#!/usr/bin/env python3
"""对拍 kernel 的 M1DDlaed5 vs Python 蓝本 dlaed5。

注意：kernel 输入是 float32（tf_mk((float)d)）⇒ Python 侧必须用 float(np.float32(x)) 复现同一输入。
判据：相对误差 < 1e-6（two-float(48bit) vs float64 差异 ~1e-14，留余量以容纳 24bit 输入）。
用法： python3 work/dstedc/sim/check_dlaed5.py <unit_out.txt>
"""
import sys

import numpy as np

sys.path.insert(0, "/home/wzh/go/cannjudge/eigh/work/dstedc")
import dstedc_lapack as DL  # noqa: E402

R = staticmethod(lambda x: float(x))  # bits=53 ⇒ R 为恒等
_r = lambda x: float(x)


def reldiff(mine, gold):
    den = max(abs(gold), 1e-30)
    return abs(mine - gold) / den


def main(path):
    worst = 0.0
    bad = 0
    n = 0
    for line in open(path):
        p = line.split()
        if len(p) != 9:
            continue
        I = int(p[0])
        d1, d2, z1, z2, rho = (float(np.float32(x)) for x in p[1:6])
        k_dlam, k_o1, k_o2 = (float(x) for x in p[6:9])
        Dd = [0.0, d1, d2]
        Z = [0.0, z1, z2]
        e_dlam, e_o1, e_o2 = DL.dlaed5(I, Dd, Z, rho, _r)
        es = [reldiff(k_dlam, e_dlam), reldiff(k_o1, e_o1), reldiff(k_o2, e_o2)]
        m = max(es)
        worst = max(worst, m)
        if m > 1e-6:
            bad += 1
            if bad <= 3:
                print(f"  MISMATCH I={I} d=({d1:.6g},{d2:.6g}) z=({z1:.6g},{z2:.6g}) rho={rho:.6g}")
                print(f"    kernel=({k_dlam:.12g},{k_o1:.12g},{k_o2:.12g})")
                print(f"    blue  =({e_dlam:.12g},{e_o1:.12g},{e_o2:.12g})")
        n += 1
    print(f"cases={n} mismatches={bad} worst_relerr={worst:.3e}")
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
