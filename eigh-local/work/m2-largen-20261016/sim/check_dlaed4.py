#!/usr/bin/env python3
"""对拍 kernel M1DDlaed4 vs Python 蓝本 dlaed4。

判据：
  - DLAM 相对误差 < 1e-6
  - DELTA(1..n) 逐元素相对误差 < 1e-6 且 **符号模式一致**（符号是最终特征向量的关键）
  - INFO 分歧仅统计（蓝本 dlaed3 忽略 INFO；TAU 恒在 (D(I),D(I+1)) 内 ⇒ 符号不受影响）
用法： python3 work/dstedc/sim/check_dlaed4.py <unit_out.txt>
"""
import sys

import numpy as np

sys.path.insert(0, "/home/wzh/go/cannjudge/eigh/work/dstedc")
import dstedc_lapack as DL  # noqa: E402

_r = lambda x: float(x)


def main(path):
    worst_lam = 0.0
    worst_del = 0.0
    bad = 0
    signbad = 0
    n = 0
    infos = {}
    for line in open(path):
        p = line.split()
        if len(p) < 5:
            continue
        n_ = int(p[0]); i_ = int(p[1]); rho = float(p[2])
        d = [0.0] + [float(np.float32(x)) for x in p[3:3 + n_]]
        z = [0.0] + [float(np.float32(x)) for x in p[3 + n_:3 + 2 * n_]]
        k_lam = float(p[3 + 2 * n_]); k_info = int(p[4 + 2 * n_])
        k_delta = [float(np.float32(x)) for x in p[5 + 2 * n_:5 + 3 * n_]]

        e_lam, e_delta, e_info = DL.dlaed4(n_, i_, d, z, rho, _r)
        lam_rel = abs(k_lam - e_lam) / max(abs(e_lam), 1e-30)
        del_rel = max(abs(k_delta[j - 1] - e_delta[j]) / max(abs(e_delta[j]), 1e-30)
                      for j in range(1, n_ + 1))
        sgn_ok = all((k_delta[j - 1] > 0) == (e_delta[j] > 0) or
                     (abs(k_delta[j - 1]) < 1e-12 and abs(e_delta[j]) < 1e-12)
                     for j in range(1, n_ + 1))
        infos[(k_info, e_info)] = infos.get((k_info, e_info), 0) + 1
        if lam_rel > 1e-6 or del_rel > 1e-6:
            bad += 1
            if bad <= 3:
                print(f"  VALUE MISMATCH n={n_} i={i_} lam_rel={lam_rel:.2e} del_rel={del_rel:.2e}")
                print(f"    kernel lam={k_lam:.12g} delta={k_delta[:5]}")
                print(f"    blue   lam={e_lam:.12g} delta={[e_delta[j] for j in range(1, min(6, n_ + 1))]}")
        if not sgn_ok:
            signbad += 1
            if signbad <= 3:
                print(f"  SIGN MISMATCH n={n_} i={i_}")
                print(f"    kernel delta={k_delta}")
                print(f"    blue   delta={[e_delta[j] for j in range(1, n_ + 1)]}")
        worst_lam = max(worst_lam, lam_rel)
        worst_del = max(worst_del, del_rel)
        n += 1
    print(f"cases={n} value_bad={bad} sign_bad={signbad} "
          f"worst_lam_rel={worst_lam:.3e} worst_delta_rel={worst_del:.3e} info_pairs={infos}")
    print("PASS" if (bad == 0 and signbad == 0) else "FAIL")
    return 0 if (bad == 0 and signbad == 0) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
