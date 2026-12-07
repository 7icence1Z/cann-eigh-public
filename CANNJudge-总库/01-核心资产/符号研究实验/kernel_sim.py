"""kernel_sim.py — 逐行复刻 CANN kernel（vZ 版）的 numpy 模拟器。

目标：复刻 kernel 的"符号轨迹"（旋转顺序/公式/跳过条件全一致），用于：
  1. 验证：模拟器 raw 输出 vs scipy 参考的对齐率 ≈ 平台实测 58.35%（8 case 平均）
  2. 预测：候选符号变换（maxabs/first/colsum/…）提交后的 pr 变化

kernel 算法（cannjudge-bot/src/op_kernel/linalg_eigh.cpp，2026-10-11 12:47 版）：
  - UPLO L: 上三角用下三角覆盖（A_eff）
  - Q = I
  - sweeps ≤ 100: 串行 p=0..n-2, q=p+1..n-1: [skip apq==0] 旋转 A + 累积 Q
    收敛判据: sqrt(off2) <= tol*||A_eff||_F（off2 在旋转前累加 2*apq^2）
  - w = diag(A)
  - MGS 重正交 Q（列序 j=0..n-1，k=0..j-1；f32 顺序累加）
  - Rayleigh 商重算 λ（Kahan；f32）
  - 选择排序（λ 升序 + Q 列置换）
  - 符号规范化（模式可切换）
float32 全路径。为速度，k 循环用 numpy 向量化（逐元素 f32 运算等价）。
"""
import numpy as np
import scipy.linalg as sla

F32 = np.float32


class KernelSim:
    def __init__(self, n, max_sweeps=100, tol=F32(1e-6), sym_mode='raw', pair_order='serial'):
        self.n = n
        self.max_sweeps = max_sweeps
        self.tol = tol
        self.sym_mode = sym_mode  # raw|maxabs|first|first_nz|colsum|diag
        self.pair_order = pair_order  # serial (p<q) | rr (round-robin rounds)

    def _sqrt(self, x):
        # kernel: SqrtScalar = sqrt + 一次牛顿精化（v7a）
        x = F32(x)
        if x <= 0:
            return F32(0)
        y = F32(np.sqrt(x))
        return F32(0.5) * (y + x / y)

    def _compute_rotation(self, app, aqq, apq):
        app, aqq, apq = F32(app), F32(aqq), F32(apq)
        if apq == 0:
            return F32(0), F32(1), F32(0)
        tau = (aqq - app) / (F32(2) * apq)
        at = tau if tau >= 0 else -tau
        if at > F32(1):
            h = at * self._sqrt(F32(1) + (F32(1) / at) * (F32(1) / at))
        else:
            h = self._sqrt(F32(1) + at * at)
        t = F32(1) / (at + h)
        if tau < 0:
            t = -t
        c = F32(1) / self._sqrt(F32(1) + t * t)
        s = t * c
        return t, c, s

    def solve(self, A, uplo='L'):
        n = self.n
        A = A.copy().astype(F32)
        # UPLO 补全（就地）
        if uplo == 'L':
            idx = np.triu_indices(n, k=1)
            A[idx] = A.T[idx]
        else:
            idx = np.tril_indices(n, k=-1)
            A[idx] = A.T[idx]
        Q = np.eye(n, dtype=F32)

        # ||A_eff||_F
        normA = F32(0)
        for i in range(n):
            for j in range(i + 1):
                v = A[i, j]
                normA = F32(normA + (v * v if i == j else F32(2) * v * v))
        normA = self._sqrt(normA)

        if self.pair_order == 'rr':
            from jacobi_ref import _round_robin_rounds
            pairs = []
            for (lo, hi) in _round_robin_rounds(n):
                pairs.extend(zip(lo.tolist(), hi.tolist()))
        else:
            pairs = [(p, q) for p in range(n - 1) for q in range(p + 1, n)]

        for _ in range(self.max_sweeps):
            off2 = F32(0)
            for p, q in pairs:
                    apq = A[p, q]
                    off2 = F32(off2 + F32(2) * apq * apq)
                    if apq == 0:
                        continue
                    t, c, s = self._compute_rotation(A[p, p], A[q, q], apq)
                    # ApplyRotationSym（向量化 k 循环，逐元素 f32）
                    app_, aqq_ = A[p, p], A[q, q]
                    A[p, p] = F32(app_ - t * apq)
                    A[q, q] = F32(aqq_ + t * apq)
                    if n > 2:
                        idx_all = np.arange(n)
                        mask = (idx_all != p) & (idx_all != q)
                        akp = A[mask, p].copy()
                        akq = A[mask, q].copy()
                        nkp = c * akp - s * akq
                        nkq = s * akp + c * akq
                        A[mask, p] = nkp; A[p, mask] = nkp
                        A[mask, q] = nkq; A[q, mask] = nkq
                    A[p, q] = F32(0); A[q, p] = F32(0)
                    # AccumQ
                    vkp = Q[:, p].copy(); vkq = Q[:, q].copy()
                    Q[:, p] = c * vkp - s * vkq
                    Q[:, q] = s * vkp + c * vkq
            if self._sqrt(off2) <= self.tol * normA:
                break

        W = np.diag(A).copy()

        # MGS 重正交（顺序 f32）
        for j in range(n):
            for k in range(j):
                dot = F32(0)
                for i in range(n):
                    dot = F32(dot + Q[i, k] * Q[i, j])
                Q[:, j] = Q[:, j] - dot * Q[:, k]
            nrm = F32(0)
            for i in range(n):
                nrm = F32(nrm + Q[i, j] * Q[i, j])
            nrm = self._sqrt(nrm)
            if nrm > 0:
                Q[:, j] = Q[:, j] / nrm

        # Rayleigh 商（Kahan 顺序 f32）
        for j in range(n):
            ssum = F32(0); kc = F32(0)
            for i in range(n):
                qij = Q[i, j]
                term = F32(qij * qij * A[i, i])
                y = F32(term - kc); tt = F32(ssum + y)
                kc = F32(F32(tt - ssum) - y); ssum = tt
                for k in range(i + 1, n):
                    term = F32(F32(2) * qij * Q[k, j] * A[i, k])
                    y = F32(term - kc); tt = F32(ssum + y)
                    kc = F32(F32(tt - ssum) - y); ssum = tt
            W[j] = ssum

        # 选择排序（λ 升序 + Q 列置换）
        for i in range(n - 1):
            m = i
            for j in range(i + 1, n):
                if W[j] < W[m]:
                    m = j
            if m != i:
                W[i], W[m] = W[m].copy(), W[i].copy()
                tmp = Q[:, i].copy()
                Q[:, i] = Q[:, m]
                Q[:, m] = tmp

        # 符号规范化（模式切换）
        Q = self._apply_sym(Q)

        return W.astype(np.float64), Q.astype(np.float64)

    def _apply_sym(self, Q):
        n = self.n
        mode = self.sym_mode
        if mode == 'raw':
            return Q
        Q = Q.copy()
        for j in range(n):
            col = Q[:, j]
            if mode == 'maxabs':
                k = int(np.argmax(np.abs(col)))
                if col[k] < 0:
                    Q[:, j] = -col
            elif mode == 'first':
                if col[0] < 0:
                    Q[:, j] = -col
            elif mode == 'first_nz':
                nz = np.nonzero(np.abs(col) > 1e-12)[0]
                if len(nz) and col[nz[0]] < 0:
                    Q[:, j] = -col
            elif mode == 'colsum':
                if col.sum() < 0:
                    Q[:, j] = -col
            elif mode == 'diag':
                if col[j] < 0:
                    Q[:, j] = -col
            elif mode == 'flipall':
                Q[:, j] = -col
        return Q


def rand_sym(n, rng):
    X = rng.standard_normal((n, n)).astype(F32)
    return ((X + X.T) / F32(2)).astype(F32)


def main():
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    rng = np.random.default_rng(11)

    modes = ['raw', 'maxabs', 'flipall']
    agree_scipy = {m: [] for m in modes}
    agree_numpy = {m: [] for m in modes}

    for t in range(trials):
        A = rand_sym(n, rng)
        _, V_sp = sla.eigh(A.astype(np.float64))
        _, V_np = np.linalg.eigh(A.astype(np.float64))
        for m in modes:
            sim = KernelSim(n, sym_mode=m)
            _, Q = sim.solve(A, 'L')
            agree_scipy[m].append(np.mean(np.sign(Q) == np.sign(V_sp)))
            agree_numpy[m].append(np.mean(np.sign(Q) == np.sign(V_np)))
        print(f"[{t+1}/{trials}] done", flush=True)

    print(f"\n=== n={n} kernel 模拟器 vs 参考（元素同号率）===")
    for m in modes:
        a = np.mean(agree_scipy[m]); b = np.mean(agree_numpy[m])
        print(f"  mode={m:9s}  vs scipy: {a:.4f} (std {np.std(agree_scipy[m]):.4f})   vs numpy: {b:.4f}")
    print("\n平台实测参考：raw=0.5835 / flipall=0.4165 / maxabs=0.5240")


if __name__ == '__main__':
    main()
