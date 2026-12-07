#!/usr/bin/env python3
"""Step 5（耗时代理）：改前 vs 改后，逐格的向量语句条数 + 主机墙钟。

真机没法测，所以用两个代理：
  (a) EIGH_PHASE_STATS 的 vecOps = kernel 实际发出的向量语句条数（确定性、与机器无关）。
      本 kernel 耗时 ≈ 语句条数 x 单条代价（w607 里 27 ns/条 的真机标定），所以条数增量
      就是真机耗时增量的**线性代理**，比主机墙钟可信。
  (b) 主机墙钟（g++ -O2 的 x86 模拟执行）—— 只作定序对照，绝对值无意义。

用法： py -3 step5_timing.py [reps]
"""
import sys
import time
from pathlib import Path
import numpy as np
import k2lib as K

HERE = Path(__file__).resolve().parent

# (n, batch, 族, gap)：前 6 个是「kmax==2 ⇒ 补丁会改变输出」的格子，后 3 个是对照
CASES = [
    (15, 1, "clu2", 1e-6),
    (16, 1, "clu2", 1e-6),
    (50, 3, "clu2", 1e-6),
    (50, 3, "random", None),
    (64, 1, "clu2", 1e-6),
    (64, 1, "random", None),
    (200, 2, "random", None),
    (256, 4, "random", None),
]


def main():
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    exes = {v: K.build(HERE / v) for v in ("var_orig", "var_fix")}
    print(f"reps={reps}（墙钟取最小值；vecOps 来自 EIGH_PHASE_STATS，确定性）\n")
    hdr = (f"{'n':>4} {'bt':>2} {'族':>7} {'gap':>6} {'kmax':>5} | {'orig vOps':>10} {'fix vOps':>10} "
           f"{'ΔvOps':>8} {'Δ%':>7} | {'orig ms':>8} {'fix ms':>8} {'Δ%':>7} | {'6n+3':>6}")
    print(hdr); print("-" * len(hdr))
    for (n, bt, fam, gap) in CASES:
        A, _ = K.fam(fam, n, 777 if fam != "clu2" else 5004, gap=gap)
        A = np.repeat(A[None, :, :], bt, axis=0)
        rec = {}
        for v, e in exes.items():
            _, W, V, err = K.run(e, A, 0, stats=True)
            st = K.parse_stats(err)
            t = []
            for _ in range(reps):
                t0 = time.perf_counter()
                K.run(e, A, 0, stats=False)
                t.append(time.perf_counter() - t0)
            rec[v] = dict(vops=st["vec_ops"], ms=1000.0 * min(t))
        km = K.kmax_of(W[0])[0]
        a, b = rec["var_orig"], rec["var_fix"]
        dv = b["vops"] - a["vops"]
        print(f"{n:>4} {bt:>2} {fam:>7} {(gap if gap else 0):>6.0e} {km:>5} | "
              f"{a['vops']:>10} {b['vops']:>10} {dv:>8} {(100.0*dv/a['vops']):>+6.2f}% | "
              f"{a['ms']:>8.1f} {b['ms']:>8.1f} "
              f"{(100.0*(b['ms']-a['ms'])/a['ms']):>+6.2f}% | {6*n+3:>6}")


if __name__ == "__main__":
    main()
