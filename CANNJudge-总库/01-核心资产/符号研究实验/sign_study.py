"""sign_study.py — 研究参考（scipy/LAPACK）特征向量的列符号规律，及我们 Jacobi 的对齐率。

问题背景：平台 pr 对 V 列符号敏感（vY 实验：pr(-V)=1-pr(V)）。
需要弄清：参考 V 的符号是否遵循某个可复现约定？
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh, complete_symmetric

rng = np.random.default_rng(42)


def col_sign_norm(V):
    """每列'最大绝对值元素取正'规范化，返回规范化后矩阵与翻转的列集合。"""
    Vn = V.copy()
    flipped = []
    for j in range(V.shape[1]):
        k = np.argmax(np.abs(V[:, j]))
        if V[k, j] < 0:
            Vn[:, j] = -Vn[:, j]
            flipped.append(j)
    return Vn, flipped


def analyze_conventions(V, name, n_trials):
    """统计矩阵 V 的各候选符号约定符合率（跨 trial 累计）。"""
    stats = {'maxabs_pos': 0, 'first_pos': 0, 'first_nonzero_pos': 0,
             'colsum_pos': 0, 'diag_pos': 0}
    total = 0
    for j in range(V.shape[1]):
        col = V[:, j]
        total += 1
        k = np.argmax(np.abs(col))
        if col[k] > 0:
            stats['maxabs_pos'] += 1
        if col[0] > 0:
            stats['first_pos'] += 1
        nz = np.nonzero(np.abs(col) > 1e-12)[0]
        if len(nz) and col[nz[0]] > 0:
            stats['first_nonzero_pos'] += 1
        if col.sum() > 0:
            stats['colsum_pos'] += 1
    return {k: v / max(total, 1) for k, v in stats.items()}


def run(n=16, trials=50, eig_gap_mode='random'):
    print(f"=== n={n}, trials={trials}, mode={eig_gap_mode} ===")
    conv_scipy = {k: 0.0 for k in ['maxabs_pos', 'first_pos', 'first_nonzero_pos', 'colsum_pos', 'diag_pos']}
    conv_numpy = {k: 0.0 for k in conv_scipy}
    agree_scipy = []
    agree_numpy = []
    agree_scipy_norm = []
    ncols = 0

    for t in range(trials):
        # 生成随机对称 float32 矩阵
        X = rng.standard_normal((n, n)).astype(np.float32)
        A = ((X + X.T) / 2).astype(np.float32)
        A_eff = complete_symmetric(A, 'L')

        w_sp, V_sp = sla.eigh(A_eff.astype(np.float64))       # scipy (dsyevr, float64)
        w_np, V_np = np.linalg.eigh(A_eff.astype(np.float64)) # numpy (dsyevd, float64)

        # scipy 输出符号统计
        for j in range(n):
            col = V_sp[:, j]
            ncols += 1
            k = np.argmax(np.abs(col))
            if col[k] > 0: conv_scipy['maxabs_pos'] += 1
            if col[0] > 0: conv_scipy['first_pos'] += 1
            nz = np.nonzero(np.abs(col) > 1e-12)[0]
            if len(nz) and col[nz[0]] > 0: conv_scipy['first_nonzero_pos'] += 1
            if col.sum() > 0: conv_scipy['colsum_pos'] += 1
            if col[j % n] > 0: conv_scipy['diag_pos'] += 1

        # numpy 输出符号统计
        for j in range(n):
            col = V_np[:, j]
            k = np.argmax(np.abs(col))
            if col[k] > 0: conv_numpy['maxabs_pos'] += 1
            if col[0] > 0: conv_numpy['first_pos'] += 1
            nz = np.nonzero(np.abs(col) > 1e-12)[0]
            if len(nz) and col[nz[0]] > 0: conv_numpy['first_nonzero_pos'] += 1
            if col.sum() > 0: conv_numpy['colsum_pos'] += 1
            if col[j % n] > 0: conv_numpy['diag_pos'] += 1

        # 我们的 Jacobi（float32 路径，与 kernel 同族）
        w_j, Q_j = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100,
                               dtype=np.float32, reorth=True)

        # 自然同号率（按元素）
        s_agree = np.mean(np.sign(Q_j) == np.sign(V_sp))
        n_agree = np.mean(np.sign(Q_j) == np.sign(V_np))
        agree_scipy.append(s_agree)
        agree_numpy.append(n_agree)

        # 规范化后同号率（对两边都做 maxabs 规范化）
        Q_jn, _ = col_sign_norm(Q_j)
        V_spn, _ = col_sign_norm(V_sp)
        agree_scipy_norm.append(np.mean(np.sign(Q_jn) == np.sign(V_spn)))

    print(f"--- scipy 输出符号约定统计（比例, 随机应=0.5）---")
    for k, v in conv_scipy.items():
        print(f"  scipy: {k:18s} = {v / max(ncols,1):.3f}")
    print(f"--- numpy 输出符号约定统计 ---")
    for k, v in conv_numpy.items():
        print(f"  numpy: {k:18s} = {v / max(ncols,1):.3f}")
    print(f"--- 我们 Jacobi vs 参考 同号率 ---")
    print(f"  vs scipy 自然:   mean={np.mean(agree_scipy):.4f}  std={np.std(agree_scipy):.4f}")
    print(f"  vs numpy 自然:   mean={np.mean(agree_numpy):.4f}  std={np.std(agree_numpy):.4f}")
    print(f"  vs scipy 双规范化后: mean={np.mean(agree_scipy_norm):.4f}  std={np.std(agree_scipy_norm):.4f}")

    # 额外：scipy 与 numpy 之间的符号一致率（两个 LAPACK 实现互比——理论上同源）
    X = rng.standard_normal((n, n)).astype(np.float32)
    A = ((X + X.T) / 2).astype(np.float32)
    A_eff = complete_symmetric(A, 'L')
    _, V_sp = sla.eigh(A_eff.astype(np.float64))
    _, V_np = np.linalg.eigh(A_eff.astype(np.float64))
    print(f"--- scipy vs numpy 同号率（单次）: {np.mean(np.sign(V_sp) == np.sign(V_np)):.4f} ---")


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    run(n=n, trials=trials)
