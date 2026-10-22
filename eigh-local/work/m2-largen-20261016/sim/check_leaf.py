#!/usr/bin/env python3
"""单叶复现 checker：kernel 的 M1DDsteqr+补偿 输出（n=16）vs numpy eigh。"""
import sys

import numpy as np

toks = open(sys.argv[1] if len(sys.argv) > 1 else '/tmp/leaf_out.txt').read()
nums = toks.split()
assert len(nums) >= 1
if '.' in nums[0] and int(float(nums[0])) != float(nums[0]):
    # 第一行不是 n ⇒ 直接从 log 抓（fallback）
    print("first token not n:", nums[0][:40])
rows = []
ci = 0
n = int(nums[0]); ci = 1
d = [float(x) for x in nums[ci:ci + n]]; ci += n
e0 = [float(x) for x in nums[ci:ci + n - 1]]; ci += n - 1
kw = [float(x) for x in nums[ci:ci + n]]; ci += n
kq = [float(x) for x in nums[ci:ci + n * n]]; ci += n * n

lam, Q = np.linalg.eigh(np.diag(d) + np.diag(e0, 1) + np.diag(e0, -1))
d_err = max(abs(kw[j] - lam[j]) / max(abs(lam[j]), 1e-30) for j in range(n))
print(f"n={n} w_rel={d_err:.3e}")
print("  kw[:5] :", ["%.4f" % x for x in kw[:5]])
print("  lam[:5]:", ["%.4f" % x for x in lam[:5]])
print("  kw trace=%.6f lam trace=%.6f" % (sum(kw), sum(lam)))
