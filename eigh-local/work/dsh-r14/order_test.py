#!/usr/bin/env python3
"""FINAL decisive test: Householder back-transform ORDER.

Correct:      V = H_0 H_1 ... H_{n-3} Z      (H_0 applied LAST, i.e. outermost)
              => loop k DESCENDING  (k=n-3 .. 0)  == "reverse" order
              This is what the kernel does.

So order is right. Then the question is why only the LAST column breaks.

Alternative hypothesis H3: the KERNEL's `M1DTridiag` is not identical to the
reference `chain_fix.tridiag`. Specifically the kernel reuses AB as W (in-place)
and writes the REMAINING A into AB. The reference does too. But the kernel does
NOT call the final `W[beg][k] = alpha` for OUT-OF-LOOP k, and more importantly
the kernel's EB write at line 2334 uses AB[(n-1)*n + (n-2)].

Let's directly test: take the kernel's OUTPUT V, and check whether column n-1
equals (H applied to a WRONG z) -- i.e. whether the CULPRIT is Z (dstedc output)
or the back-transform. We can do this because V[:, j] = H z_j, so z_j = H^T V[:,j].

If H is orthogonal and V[:,n-1] has norm != 1, then z_{n-1} = H^T V[:,n-1] also has
norm != 1, so the corruption is in Z's last column (from dstedc), NOT in H.
"""
import sys
import numpy as np

sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/work/householder')
import chain_fix as C


def lcg(seed, count):
    s = seed
    out = []
    for _ in range(count):
        s = (s * 6364136223846793005 + 1442695040888963407) % (2 ** 64)
        out.append(((s >> 33) & 0xFFFFFF) / 16777216.0 - 0.5)
    return out


def build(seed, n, b):
    vals = lcg(seed + 0x1000 * b, n * (n + 1) // 2)
    A = np.zeros((n, n))
    k = 0
    for i in range(n):
        for j in range(i + 1):
            A[i, j] = vals[k]; A[j, i] = vals[k]; k += 1
    return A.astype(np.float32).astype(np.float64)


def load_kernel(path, n, b):
    h = open(path).readline().split()
    v = [float(x) for x in open(path).read().split()[4:]]
    it = iter(v)
    for bi in range(b + 1):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
    return V, w


n = 128
path = '/home/wzh/go/cannjudge/eigh/work/dsh-r14/simbuild/y128b16.txt'
for b in (1, 2, 7, 8):
    A32 = build(101, n, b)
    Vk, wk = load_kernel(path, n, b)
    R = C.mk_R(48)
    d, e, tau, Vh = C.tridiag(A32, R)
    # Build H explicitly in float64 as product of the 126 reflections (reverse order)
    # kernel/ref apply: out <- (I - beta v v^T) out, for k = n-3 .. 0
    def applyH(x, taus, Vhs):
        y = np.array(x, dtype=float)
        for k in range(n - 3, -1, -1):
            bta = float(taus[k])
            if bta == 0.0:
                continue
            beg = k + 1
            pr = y[beg]
            for r in range(beg + 1, n):
                pr += float(Vhs[k][r]) * y[r]
            pr *= bta
            y[beg] -= pr
            for r in range(beg + 1, n):
                y[r] -= float(Vhs[k][r]) * pr
        return y

    def applyHT(x, taus, Vhs):
        # H^T = H_{n-3} ... H_0  (reverse the reverse) => ascending
        y = np.array(x, dtype=float)
        for k in range(0, n - 2):
            bta = float(taus[k])
            if bta == 0.0:
                continue
            beg = k + 1
            pr = y[beg]
            for r in range(beg + 1, n):
                pr += float(Vhs[k][r]) * y[r]
            pr *= bta
            y[beg] -= pr
            for r in range(beg + 1, n):
                y[r] -= float(Vhs[k][r]) * pr
        return y

    # recover Z from kernel V
    Zk = np.column_stack([applyHT(Vk[:, j], tau, Vh) for j in range(n)])
    # recover Z from reference
    print(f"\n=== batch {b} ===")
    print(f"  kernel V col n-1 norm = {np.linalg.norm(Vk[:,n-1]):.6f}")
    print(f"  recovered kernel Z col n-1 norm = {np.linalg.norm(Zk[:,n-1]):.6f}  "
          f"(if != 1 the Z from dstedc is already broken)")
    print(f"  recovered kernel Z orth defect = {np.abs(Zk.T@Zk-np.eye(n)).max():.3e}")
    # check H is orthogonal
    Hc = np.column_stack([applyH(np.eye(n)[:, j], tau, Vh) for j in range(n)])
    print(f"  ||H^T H - I||inf = {np.abs(Hc.T@Hc-np.eye(n)).max():.3e}")
    # column norm profile of recovered Z
    nz = np.linalg.norm(Zk, axis=0)
    print(f"  recovered Z column norms: min={nz.min():.6f} max={nz.max():.6f} "
          f"argmin={int(nz.argmin())} argmax={int(nz.argmax())}")
    print(f"  norms of cols 120..127: {np.round(nz[120:],5).tolist()}")
