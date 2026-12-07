#!/usr/bin/env python3
"""Step 1：在**未改一字**的副本（var_orig）上复现 kmax==2 的雷。

构造：A = Q D Qᵀ，Q Haar 随机，D = 等差数列（谱宽 2）中把相邻两个特征值压到 gap（相对谱宽）。
      这正好落进 kmax==2（相邻间隔 < 1e-3*谱宽，且只有一对）⇒ 走快路但不做 MGS。

用法： py -3 step1_repro.py [n 列表] [变体目录]
输出：逐 (n, gap) 的 lam occ / orth occ / ‖VᵀV−I‖_F / kmax / 段长 >=2 的簇。
"""
import sys
from pathlib import Path
import numpy as np
import k2lib as K

HERE = Path(__file__).resolve().parent


def main():
    ns = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "16,50,64").split(",")]
    var = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "var_orig"
    exe = K.build(var)
    print("变体 =", var.name, " exe =", exe.name)
    gaps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    print(f"{'n':>4} {'gap':>7} {'kmax':>5} {'lam occ':>9} {'orth occ':>10} {'||VtV-I||F':>11} "
          f"{'recon occ':>10} {'fin':>5}  runs>=2")
    for n in ns:
        for g in gaps:
            A, info = K.fam("clu2", n, 1234, gap=g)
            _, W, V, _ = K.run(exe, A, 0)
            km, runs = K.kmax_of(W[0])
            r = K.judge(A, 0, W[0], V[0])
            print(f"{n:>4} {g:>7.0e} {km:>5} {r['lam']/K.TOL:>9.3g} {r['orth']/K.TOL:>10.3g} "
                  f"{r['orth']:>11.4g} {r['recon']/K.TOL:>10.3g} {str(r['fin']):>5}  {runs}")


if __name__ == "__main__":
    main()
