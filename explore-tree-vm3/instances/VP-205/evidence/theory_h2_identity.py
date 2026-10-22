#!/usr/bin/env python3
"""VP-205 诊断（纯 stdlib 版）：H = I - 2 v v^T 是对合(H^2=I)。
因此「同一 v_hat 投影两遍」在数学上把第一遍撤销，w2 精确等于 -w1，
不是重正交化。用与 kernel 相同的 f32 算法（tsum_add 补偿累加）复算。
"""
import math
import random
import struct


def f32(x):
    return struct.unpack('f', struct.pack('f', x))[0]


def tsum_add(s, c, x):
    x = f32(x)
    t = f32(s + x)
    bb = f32(t - s)
    c = f32(c + f32(f32(s - f32(t - bb)) + f32(x - bb)))
    return t, c


def house_pass(v, x, j, m):
    s = 0.0
    c = 0.0
    for i in range(j, m):
        s, c = tsum_add(s, c, f32(v[i] * x[i]))
    w = f32(2.0 * f32(s + c))
    for i in range(j, m):
        x[i] = f32(x[i] - f32(v[i] * w))
    return x, w


def norm(a):
    return math.sqrt(sum(float(t) * float(t) for t in a))


def build_v(col, j, m):
    a0 = col[j]
    s = 0.0
    c = 0.0
    for i in range(j, m):
        s, c = tsum_add(s, c, f32(col[i] * col[i]))
    nrm = f32(math.sqrt(f32(s + c)))
    alpha = f32(-nrm) if a0 >= 0 else nrm
    v0 = f32(a0 - alpha)
    vtv = 0.0
    vtvC = 0.0
    vtv, vtvC = tsum_add(vtv, vtvC, f32(v0 * v0))
    for i in range(j + 1, m):
        vtv, vtvC = tsum_add(vtv, vtvC, f32(col[i] * col[i]))
    vtv = f32(vtv + vtvC)
    nv = f32(math.sqrt(vtv))
    invv = f32(1.0 / nv) if nv > 0 else 0.0
    v = [0.0] * m
    v[j] = f32(v0 * invv)
    for i in range(j + 1, m):
        v[i] = f32(col[i] * invv)
    return v


def main(m=64, n=16, seed=7):
    random.seed(seed)
    A = [[f32(random.gauss(0.0, 1.0)) for _ in range(n)] for _ in range(m)]
    j = 0
    col = [A[i][j] for i in range(m)]
    v = build_v(col, j, m)

    x0 = [f32(random.gauss(0.0, 1.0)) for _ in range(m)]
    x1, w1 = house_pass(v, x0[:], j, m)
    x2, w2 = house_pass(v, x1[:], j, m)

    nx0 = norm(x0)
    print(f"m={m} n={n} j={j}")
    print(f"  w1={w1!r}  w2={w2!r}  w1+w2={f32(w1 + w2)!r}")
    print(f"  ||x1-x0||/||x0|| = {norm([a - b for a, b in zip(x1, x0)]) / nx0:.3e}   (第一遍：真投影)")
    print(f"  ||x2-x0||/||x0|| = {norm([a - b for a, b in zip(x2, x0)]) / nx0:.3e}   (两遍：回到原列)")
    print(f"  ||x2-x1||/||x1|| = {norm([a - b for a, b in zip(x2, x1)]) / norm(x1):.3e}   (第二遍的位移量)")
    print(f"  v^T x1 = {sum(f32(v[i] * x1[i]) for i in range(m)):.6e}  (反射：沿 v 分量取反 = -v^T x0，不是清零)")
    print(f"  v^T x2 = {sum(f32(v[i] * x2[i]) for i in range(m)):.6e}  (两遍后回到 +v^T x0)")

    def cos_cols(mat, c0=0, c1=1):
        a = [mat[i][c0] for i in range(m)]
        b = [mat[i][c1] for i in range(m)]
        return abs(sum(float(p) * float(q) for p, q in zip(a, b))) / (norm(a) * norm(b))

    A1 = [row[:] for row in A]
    A2 = [row[:] for row in A]
    for c in range(1, n):
        colv = [A1[i][c] for i in range(m)]
        newc, _ = house_pass(v, colv[:], j, m)
        for i in range(m):
            A1[i][c] = newc[i]
        colv = [A2[i][c] for i in range(m)]
        newc, _ = house_pass(v, colv[:], j, m)
        newc, _ = house_pass(v, newc[:], j, m)
        for i in range(m):
            A2[i][c] = newc[i]
    print(f"  |cos(col0,col1)|: 原列={cos_cols(A):.3e} 一遍={cos_cols(A1):.3e} 两遍={cos_cols(A2):.3e}")
    print("  => 两遍 == 原列：第二遍撤销第一遍（H^2=I），并未重正交")


if __name__ == "__main__":
    main()
