#!/usr/bin/env python3
"""判别实验：n>25 时 golden(dstedc) 的特征向量符号是否服从简单规范化规则？

若规则成立率 100% ⇒ kernel 只需在自家特征向量上加该规则（省掉复刻 dstedc）。
若不足 100% ⇒ 符号是分治过程的自然输出，必须复刻 dstedc。

规则候选：
  R1 首元素为正          Z[0,j] > 0
  R2 最大绝对值分量为正   sign(Z[k,j]) 其中 k=argmax|Z[:,j]|
  R3 首非零元素为正      Z[first_nonzero,j] > 0
"""
import numpy as np
import scipy.linalg as sla
import scipy.linalg.lapack as spl

def check_rules(V):
    n = V.shape[1]
    r1 = r2 = r3 = 0
    for j in range(n):
        col = V[:, j]
        if col[0] > 0: r1 += 1
        if col[np.argmax(np.abs(col))] > 0: r2 += 1
        nz = np.nonzero(np.abs(col) > 1e-12)[0]
        if len(nz) and col[nz[0]] > 0: r3 += 1
    return r1/n, r2/n, r3/n

print(f"{'n':>4} | {'R1首元素+':>9} | {'R2最大分量+':>11} | {'R3首非零+':>9} | {'V_evd vs numpy 反号':>18}")
print("-" * 70)
for n in (16, 25, 26, 32, 50, 64):
    acc = [0.0, 0.0, 0.0]; flips = 0; cols = 0
    for t in range(3):
        rng = np.random.default_rng(8100 + n * 10 + t)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        A = Q @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q.T
        A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
        wg, Vg = np.linalg.eigh(A)
        w, V = sla.eigh(A, driver='evd')
        # 排序对齐（evd 已升序；numpy 也升序 ⇒ 直接比列）
        a = check_rules(V)
        acc = [acc[i] + a[i] for i in range(3)]
        flips += sum(1 for j in range(n) if float(np.dot(V[:, j], Vg[:, j])) < 0)
        cols += n
    print(f"{n:>4} | {acc[0]/3:>9.1%} | {acc[1]/3:>11.1%} | {acc[2]/3:>9.1%} | {flips/cols:>17.1%}")
print()
print("判读: 任一规则列 100% ⇒ 规范化存在（省工程）；均不足 100% ⇒ 符号=分治自然输出（须复刻）")
