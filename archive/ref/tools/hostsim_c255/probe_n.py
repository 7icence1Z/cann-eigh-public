# -*- coding: utf-8 -*-
"""probe_n.py -- 细看某个 n 的 λ 逐个误差与向量归属，用于定位 n=56 这种
“λ 错、但 V 正交”的局部异常。

用法： py -3 probe_n.py --variant var_orig --n 56 --mode 0 --seed 12345
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="var_orig")
    ap.add_argument("--n", type=int, default=56)
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--uplo", type=int, default=0)
    a = ap.parse_args()
    out = HERE / ("_probe_%d.bin" % a.n)
    ok, msg = R.build_and_run(HERE / a.variant, a.n, 1, a.uplo, a.mode, a.seed, out)
    if not ok:
        print("运行失败:", msg[:400])
        return
    n, b, A, W, V = R.load_out(out)
    Aef = np.tril(A[0].astype(np.float64)) + np.tril(A[0].astype(np.float64), -1).T
    w_ref, Vref = np.linalg.eigh(Aef)
    w = W[0].astype(np.float64)
    Vl = V[0].astype(np.float64)
    d = np.abs(w - w_ref)
    o1 = d / (1e-4 + 1e-4 * np.abs(w_ref))
    print("# n=%d mode=%d seed=%d  占位 o1=%.3e  o2=%.3e"
          % (n, a.mode, a.seed, float(o1.max()),
             float(np.linalg.norm(Vl.T @ Vl - np.eye(n), "fro") / 1e-4)))
    print("  #lambda 超差 (o1_i>1) = %d / %d" % (int((o1 > 1).sum()), n))
    print("  #|dl|>1e-3 = %d" % int((d > 1e-3).sum()))
    bad = np.where(o1 > 1)[0]
    print("  超差下标:", " ".join(str(int(i)) for i in bad[:80]))
    C = np.abs(Vref.T @ Vl)
    own = np.argmax(C, axis=0)
    print("  重复归属数 = %d" % int(own.size - np.unique(own).size))
    # V 到底是不是 A 的特征基？每列在 A 参考特征基下的能量应 ≈1
    T = Vref.T @ Vl
    ec = np.sum(T * T, axis=0)
    print("  列能量(在 A 参考基下): min %.3f  mean %.3f  max %.3f   (≈1 表示 V 是 A 的特征基)"
          % (float(ec.min()), float(ec.mean()), float(ec.max())))
    rn = np.sum(Vl * Vl, axis=1)
    print("  行能量: 前6 %.3f %.3f %.3f %.3f %.3f %.3f ; 末8 %s"
          % (rn[0], rn[1], rn[2], rn[3], rn[4], rn[5],
             " ".join("%.3f" % v for v in rn[-8:])))
    # Rayleigh 商：V 的每列对 A 的 Rayleigh 值，是否等于参考 λ
    wr = np.einsum("ij,ik,kj->j", Vl, Aef, Vl)
    print("  Rayleigh 商 vs w_ref: max|wr-w_ref| = %.3e ; vs w_out: max|wr-w_out| = %.3e"
          % (float(np.max(np.abs(np.sort(wr) - w_ref))), float(np.max(np.abs(np.sort(wr) - w)))))
    print("  逐位对比（前 12 个 + 所有超差位）:")
    idx = list(bad[:12]) if bad.size else []
    idx += [i for i in range(min(6, n)) if i not in idx]
    for i in sorted(set(int(t) for t in idx)):
        print("    i=%3d  w_out=%.8e  w_ref=%.8e  |dl|=%.3e  o1_i=%.2e  own=%d"
              % (i, w[i], w_ref[i], d[i], o1[i], own[i]))
    out.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
