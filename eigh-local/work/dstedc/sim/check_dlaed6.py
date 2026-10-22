#!/usr/bin/env python3
"""对拍 kernel M1DDlaed6 vs Python 蓝本 dlaed6。输入按 float32 复现。"""
import sys

import numpy as np

sys.path.insert(0, "/home/wzh/go/cannjudge/eigh/work/dstedc")
import dstedc_lapack as DL  # noqa: E402

_r = lambda x: float(x)


def main(path):
    worst = 0.0
    bad = 0
    n = 0
    infos = {}
    for line in open(path):
        p = line.split()
        if len(p) != 12:
            continue
        kniter = int(p[0]); orgati = bool(int(p[1]))
        d1, d2, d3, z1, z2, z3, rho, finit = (float(np.float32(x)) for x in p[2:10])
        k_tau = float(p[10]); k_info = int(p[11])
        D = [0.0, d1, d2, d3]
        Z = [0.0, z1, z2, z3]
        e_tau, e_info = DL.dlaed6(kniter, orgati, rho, D, Z, finit, _r)
        den = max(abs(e_tau), 1e-30)
        rel = abs(k_tau - e_tau) / den
        infos[(k_info, e_info)] = infos.get((k_info, e_info), 0) + 1
        if rel > 1e-6 or k_info != e_info:
            bad += 1
            if bad <= 3:
                print(f"  MISMATCH kniter={kniter} orgati={orgati} d=({d1:.6g},{d2:.6g},{d3:.6g}) "
                      f"z=({z1:.6g},{z2:.6g},{z3:.6g}) rho={rho:.6g} finit={finit:.6g}")
                print(f"    kernel tau={k_tau:.12g} info={k_info}")
                print(f"    blue   tau={e_tau:.12g} info={e_info}")
        worst = max(worst, rel)
        n += 1
    print(f"cases={n} mismatches={bad} worst_relerr={worst:.3e} info_pairs={infos}")
    print("PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
