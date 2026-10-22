# 静态标量操作计数（每 batch），用于解释「扁平化/常量化」可作用的面。
# 注意：这是源码级操作计数，不是实测时间；仅为收益可解释性提供量级。
def count(m, n, k):
    assert n <= m
    t_tr = m * (n + k)                      # 转置 A/B：m*n + m*k 次 Get+Set
    # QR
    sq = sum(m - j for j in range(n))       # 列平方和
    vt = sum(m - j for j in range(n))       # vtv
    vw = sum(m - j for j in range(n))       # 写 ubV
    q3a = sum(2 * (n - j - 1) * (m - j) for j in range(n))   # A 右侧列：乘加+更新
    q3b = sum(2 * k * (m - j) for j in range(n))             # B 全部列
    # 回代：k 列 × (n 次除法/更新 + Σ j 次 axpy)
    bs = k * (n + n * (n - 1) // 2)
    res = k * n * (m - n) if m > n else 0                     # residuals
    total = t_tr + sq + vt + vw + q3a + q3b + bs + res
    return dict(transpose=t_tr, qr_sq=sq, qr_vtv=vt, qr_vw=vw, qr_3a=q3a,
                qr_3b=q3b, backsolve=bs, residuals=res, total=total)

shapes = [(64, 8, 8, 1), (512, 16, 32, 1), (3072, 64, 48, 4),
          (45, 9, 5, 1), (300, 25, 12, 1), (2400, 60, 40, 4)]
print(f"{'n*k*batch':>10} {'m':>5} {'n':>4} {'k':>3} {'b':>2} {'QR3a占比':>9} {'QR合计占比':>10} {'total/batch':>12}")
for pr, n, k, b in shapes:
    m = 1024
    c = count(m, n, k)
    qr = c['qr_sq'] + c['qr_vtv'] + c['qr_vw'] + c['qr_3a'] + c['qr_3b']
    print(f"{pr:>10} {m:>5} {n:>4} {k:>3} {b:>2} {100*c['qr_3a']/c['total']:>8.1f}% {100*qr/c['total']:>9.1f}% {c['total']:>12,}")
print()
print("注：pr 分母 = n*k*batch；m 取平台约束上界 1024。")
