"""sign_study2.py — 对齐率谱：our_raw vs conv(scipy_ref) for various conventions.

假设平台参考 V = ref[conv]（某规范化形态）。若正确，our 在对应 conv 下对齐率会
显著偏离 50%。本实验在所有候选 conv 上测"our_raw vs conv(ref)"与"our_conv vs conv(ref)"。
"""
import sys
import numpy as np
import scipy.linalg as sla

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh, complete_symmetric

rng = np.random.default_rng(7)


def conv_maxabs(V):
    Vn = V.copy()
    for j in range(V.shape[1]):
        k = np.argmax(np.abs(V[:, j]))
        if V[k, j] < 0:
            Vn[:, j] = -Vn[:, j]
    return Vn


def conv_first(V):
    Vn = V.copy()
    for j in range(V.shape[1]):
        if Vn[0, j] < 0:
            Vn[:, j] = -Vn[:, j]
    return Vn


def conv_first_nz(V):
    Vn = V.copy()
    for j in range(V.shape[1]):
        nz = np.nonzero(np.abs(Vn[:, j]) > 1e-12)[0]
        if len(nz) and Vn[nz[0], j] < 0:
            Vn[:, j] = -Vn[:, j]
    return Vn


def conv_colsum_pos(V):
    Vn = V.copy()
    for j in range(V.shape[1]):
        if Vn[:, j].sum() < 0:
            Vn[:, j] = -Vn[:, j]
    return Vn


def conv_diag_pos(V):
    Vn = V.copy()
    for j in range(V.shape[1]):
        if Vn[j, j] < 0:
            Vn[:, j] = -Vn[:, j]
    return Vn


CONVS = {
    'raw':       lambda V: V,
    'maxabs':    conv_maxabs,
    'first':     conv_first,
    'first_nz':  conv_first_nz,
    'colsum':    conv_colsum_pos,
    'diag':      conv_diag_pos,
}


def col_agreement(V1, V2):
    d = np.einsum('ij,ij->j', V1, V2)
    return np.mean(d > 0)


def run(n=16, trials=30):
    print(f"=== n={n}, trials={trials} ===")
    # 统计矩阵：entry[c1][c2] = mean element agreement of conv_c1(our) vs conv_c2(ref)
    keys = list(CONVS.keys())
    elem = {k: [] for k in keys}     # our_raw vs conv(ref)
    elem_cc = {(a, b): [] for a in keys for b in keys}  # our_conv_a vs ref_conv_b
    col_raww = {k: [] for k in keys}

    for t in range(trials):
        X = rng.standard_normal((n, n)).astype(np.float32)
        A = ((X + X.T) / 2).astype(np.float32)
        A_eff = complete_symmetric(A, 'L')
        # 参考：scipy float64
        _, V_ref = sla.eigh(A_eff.astype(np.float64))
        # 我们：f32 jacobi（同 kernel 族）
        _, Q_ours = jacobi_eigh(A, uplo='L', tol=1e-6, max_sweeps=100,
                                dtype=np.float32, reorth=True)
        Q_ours = Q_ours.astype(np.float64)

        ref_c = {k: f(V_ref) for k, f in CONVS.items()}
        our_c = {k: f(Q_ours) for k, f in CONVS.items()}

        for k in keys:
            elem[k].append(np.mean(np.sign(Q_ours) == np.sign(ref_c[k])))   # our_raw vs conv_k(ref)
            col_raww[k].append(col_agreement(Q_ours, ref_c[k]))
        for a in keys:
            for b in keys:
                elem_cc[(a, b)].append(np.mean(np.sign(our_c[a]) == np.sign(ref_c[b])))

    print("--- our_raw vs conv_k(ref)：元素同号率（均值±std）---")
    for k in keys:
        print(f"  ref[{k:8s}] : {np.mean(elem[k]):.4f} ± {np.std(elem[k]):.4f}   col={np.mean(col_raww[k]):.4f}")
    print()
    print("--- our_conv[a] vs ref_conv[b]：元素同号率（均值）---")
    header = "        " + "".join(f"{b:>9s}" for b in keys)
    print(header)
    for a in keys:
        row = f"  {a:8s}"
        for b in keys:
            v = np.mean(elem_cc[(a, b)])
            row += f" {v:8.4f}"
        print(row)


if __name__ == '__main__':
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    run(n=n, trials=trials)
