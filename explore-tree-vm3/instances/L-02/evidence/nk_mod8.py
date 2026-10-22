#!/usr/bin/env python3
# 判据 1：对任务书给定的 (n,k) 计算 n*k%8、cpS 字节数与 alignUp8 后的 pad 量
pairs = [(16, 4), (64, 4), (96, 4), (256, 4), (384, 4), (1, 1), (48, 1), (64, 64)]
for n, k in pairs:
    p = n * k
    pad = (p + 7) // 8 * 8 - p
    print(f"n={n:4d} k={k:3d} n*k={p:6d} n*k%8={p % 8} bytes={p * 4:6d} "
          f"bytes%32={p * 4 % 32} alignUp8={(p + 7) // 8 * 8:6d} pad_floats={pad}")
