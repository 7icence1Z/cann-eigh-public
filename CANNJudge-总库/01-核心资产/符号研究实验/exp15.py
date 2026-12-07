"""exp15.py — evr vs evd 符号差异的列位置分析：差异列是否对应小的特征值间隔？"""
import numpy as np
import scipy.linalg as sla
rng = np.random.default_rng(999)

def tri_rand(n):
    A = np.zeros((n, n))
    A[np.arange(n), np.arange(n)] = rng.uniform(1, 10, n)
    e = rng.uniform(-2, 2, n - 1)
    i = np.arange(n - 1)
    A[i, i + 1] = e; A[i + 1, i] = e
    return A

print("=== evr vs evd 差异列 vs 特征值间隔 ===")
for t in range(8):
    A = tri_rand(16)
    w, Ve = sla.eigh(A, driver='evr')
    w2, Vd = sla.eigh(A, driver='evd')
    assert np.allclose(w, w2, atol=1e-8)
    gaps = np.diff(w)
    diff_cols = []
    for j in range(16):
        if not np.array_equal(np.sign(Ve[:, j]), np.sign(Vd[:, j])):
            diff_cols.append(j)
    # 对每个差异列，报告其两侧的特征值间隔（若为边界则报告单侧）
    info = []
    for j in diff_cols:
        g = gaps[j] if j < 15 else float('inf')
        gl = gaps[j-1] if j > 0 else float('inf')
        info.append((j, min(g, gl)))
    gaps_sorted = np.sort(gaps)
    print(f"trial{t}: 差异列数={len(diff_cols):2d}  差异列的最小邻间隔: {[f'{x[1]:.2e}' for x in info[:6]]}")
    print(f"         全部间隔的 2 个最小值: {gaps_sorted[:2]}, 中位数: {np.median(gaps):.2e}")
