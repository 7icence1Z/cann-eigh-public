"""G0 可行性闸门 —— LAPACK 家族内部特征向量符号是否一致？

问题：平台 golden 的列符号来自哪个算法？能否用 dsyev（Householder + 隐式 QL/QR）复刻？

判读：
  absQ_match = 1.0 且 sign_neg = 0   ⇒ 该 driver 与 numpy 符号一致（可直接复刻）
  absQ_match = 1.0 但 sign_neg ≈ n/2 ⇒ 符号不一致（需复刻该 driver 的完整流程）
"""
import numpy as np
import scipy.linalg as sla

rng = np.random.default_rng(20261011)


def rnd_sym(n, dtype):
    X = rng.standard_normal((n, n))
    A = (X + X.T) / 2
    return A.astype(dtype)


def report(n, dtype, drivers):
    A = rnd_sym(n, dtype)
    Ad = A.astype(np.float64)
    try:
        w_np, Q_np = np.linalg.eigh(Ad)
    except Exception as e:
        print(f'n={n} numpy FAIL {e}')
        return
    print(f'--- n={n} dtype={np.dtype(dtype).name} ---')
    for drv in drivers:
        try:
            w, Q = sla.eigh(Ad, driver=drv)
        except Exception as e:
            print(f'   driver={drv:4s} FAIL {e}')
            continue
        dots = np.array([np.dot(Q_np[:, j], Q[:, j]) for j in range(n)])
        # 也按"整体翻转"修正后再看
        if (dots < 0).sum() > (n // 2):
            dots = -dots
        absq = float(np.isclose(np.abs(Q), np.abs(Q_np), rtol=1e-6, atol=1e-8).mean())
        lam = float(np.abs(w - w_np).max())
        print(f'   driver={drv:4s} lam_max_err={lam:.3e}  |Q|match={absq:.4f}  '
              f'sign_neg={int((dots < 0).sum()):3d}/{n}  sign_pos={int((dots > 0).sum()):3d}')


DRIVERS = ['ev', 'evd', 'evr']
for n in (4, 8, 16, 24, 32, 64, 128):
    report(n, np.float64, DRIVERS)

print('\n=== float32 输入（平台口径）===')
for n in (16, 64):
    report(n, np.float32, DRIVERS)

print('\n=== 同一矩阵的重复性（numpy 自身是否确定）===')
A = rnd_sym(32, np.float64)
w1, Q1 = np.linalg.eigh(A)
w2, Q2 = np.linalg.eigh(A)
print('  numpy 自身重复调用 列符号不同列数 =',
      int(sum(1 for j in range(32) if np.dot(Q1[:, j], Q2[:, j]) < 0)))
