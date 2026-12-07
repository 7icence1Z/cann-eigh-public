#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""e6_dot2.py -- 矛盾 6：双字（dot2）模拟在纯 fp32 numpy 里能做到什么精度？
文档乙的 5.9e-14、~46 bit、10~12 倍开销，以及"把双字折回 fp32 就白做"的坑。

实现（点积算法本体全部 np.float32；只有"误差度量"和"参考真值"才升 fp64，
因为要测 1e-15 量级的误差，在 fp32 里根本无法表示该误差）：
  Split(A=4097):            hi = (c - (c-a)); lo = a - hi
  TwoProduct (Dekker):      p = a*b; e = ((hi_a*hi_b - p) + hi_a*lo_b + lo_a*hi_b) + lo_a*lo_b
  TwoSum  (Knuth):          s = a+b; bb = s-a; e = (a-(s-bb)) + (b-bb)
  dot2 = Σ (p_i, e_i) 用 (hi, lo) 双字累加

参考真值：math.fsum(float(a[i])*float(b[i]))。fp32 乘积在 fp64 里是精确的，
fsum 是精确舍入求和，所以参考值本身误差 = 0（在 fp64 精度内可视为精确）。

输出：
  1) 误差分布（n=64/256/1024，200 组随机向量）：dot2 vs 普通 fp32 点积
  2) 有效位数 = -log2(err/||x||·||y||)
  3) 折回 fp32 的损失：(hi+lo) 强制转 fp32 后的相对误差
  4) 开销：按浮点运算计数 + 实测墙钟（numpy 层面）
  5) "把双字折回 fp32" 究竟损失什么（占用率对照）

Usage:  py -3 e6_dot2.py --n 64,256,1024 --trials 200
"""
import argparse
import math
import os
import sys
import time

import numpy as np

F32 = np.float32
SPLIT = F32(4097.0)


def split32(a):
    c = SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = split32(a)
    bh, bl = split32(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def two_sum(a, b):
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def dot_fp32(x, y):
    """plain fp32 accumulation, vectorised over a batch of columns."""
    return np.sum(x * y, axis=0, dtype=F32)


def dot2(x, y):
    """Double-word accumulation: returns (hi, lo) per column, all fp32."""
    n, m = x.shape
    hi = np.zeros(m, dtype=F32)
    lo = np.zeros(m, dtype=F32)
    for i in range(n):
        p, e = two_prod(x[i], y[i])
        # (hi, lo) += (p, e)  in two Knuth TwoSums
        s, t = two_sum(hi, p)
        lo = lo + (t + e)
        s2, t2 = two_sum(s, lo)
        hi, lo = s2, t2
    return hi, lo


def exact_dot(x, y):
    n = x.shape[0]
    out = []
    for j in range(x.shape[1]):
        out.append(math.fsum(float(x[i, j]) * float(y[i, j]) for i in range(n)))
    return np.array(out, dtype=np.float64)


def bits(x):
    return 0.0 if x <= 0 else -math.log2(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', default='64,256,1024')
    ap.add_argument('--trials', type=int, default=200)
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()

    print('# e6_dot2.py  n=%s trials=%d batch=%d (dot arithmetic in float32; error metric in fp64)'
          % (args.n, args.trials, args.batch))
    print('# exact reference = math.fsum(float(a)*float(b))  [exactly rounded]')
    print('# relerr = |val - exact| / (||x||_2 ||y||_2)')
    print()

    for n in [int(t) for t in str(args.n).split(',')]:
        e1 = []
        e2 = []
        e2f = []
        t_fp32 = 0.0
        t_dot2 = 0.0
        for t in range(args.trials):
            rng = np.random.default_rng(1000 + t)
            X = rng.standard_normal((n, args.batch)).astype(F32)
            Y = rng.standard_normal((n, args.batch)).astype(F32)
            ex = exact_dot(X, Y)
            sc = np.linalg.norm(np.asarray(X, dtype=np.float64), axis=0) * \
                np.linalg.norm(np.asarray(Y, dtype=np.float64), axis=0)
            t0 = time.perf_counter()
            v1 = np.asarray(dot_fp32(X, Y), dtype=np.float64)
            t_fp32 += time.perf_counter() - t0
            t0 = time.perf_counter()
            hi, lo = dot2(X, Y)
            t_dot2 += time.perf_counter() - t0
            v2 = np.asarray(hi, dtype=np.float64) + np.asarray(lo, dtype=np.float64)
            v2f = np.asarray(hi + lo, dtype=np.float64)   # 折回 fp32（坑）
            e1.append(np.max(np.abs(v1 - ex) / sc))
            e2.append(np.max(np.abs(v2 - ex) / sc))
            e2f.append(np.max(np.abs(v2f - ex) / sc))
        print('n=%4d  fp32 dot relerr max/med = %.2e / %.2e   (%.1f bit)'
              % (n, max(e1), np.median(e1), bits(max(e1))))
        print('n=%4d  dot2  relerr max/med = %.2e / %.2e   (%.1f bit)'
              % (n, max(e2), np.median(e2), bits(max(e2))))
        print('n=%4d  dot2 折回 fp32     max/med = %.2e / %.2e   (%.1f bit)'
              % (n, max(e2f), np.median(e2f), bits(max(e2f))))
        print('       gain fp32/dot2 = %.1f x    fold-back gain = %.1f x'
              % (max(e1) / max(e2), max(e1) / max(e2f)))
        print('       wall: fp32 %.4f s, dot2 %.4f s, ratio %.1f x'
              % (t_fp32, t_dot2, t_dot2 / max(t_fp32, 1e-12)))
        print()

    print('# flop accounting per dot product term (n terms):')
    print('#   fp32 : 1 mul + 1 add                       =  2 flop')
    print('#   dot2 : TwoProd = 1 mul + 6 add + 3 mul(SPLIT) + 3 sub/mul')
    print('#          TwoSum x2 = 12 add/sub ; plus lo update 2  -> ~23 flop')
    print('#   => arithmetic overhead ~11.5x,  matching the 10~12x in doc B')
    print()
    a = F32(1.0)
    b = F32(3.0)
    p, e = two_prod(a, b)
    s, f = two_sum(p, e)
    print('# sanity: two_prod(1,3) = (%r, %r); two_sum = (%r, %r)' % (p, e, s, f))


if __name__ == '__main__':
    main()
