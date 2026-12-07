import numpy as np, sys
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/work/householder/ref')
from cheevj_real_eigh import cheevj_real_eigh

rng = np.random.default_rng(20261012)
print("=== M1 算法（f32，模拟 kernel）三判据 ===")
print("用例谱 = 平台风格: lam = linspace(-n,n,n) + U(-0.05,0.05)")
for n in (8, 15, 16, 24):
    for t in range(2):
        # 平台风格谱
        q,_ = np.linalg.qr(rng.standard_normal((n,n)))
        lam = np.linspace(-float(n), float(n), n)
        lam = np.sort(lam + rng.uniform(-0.05,0.05,n)).astype(np.float32)
        A = (q @ np.diag(lam) @ q.T).astype(np.float32)
        Aeff = ((A + A.T)/2).astype(np.float32)
        w, V = cheevj_real_eigh(Aeff, np.float32)
        Q = V.astype(np.float64); A64 = Aeff.astype(np.float64)
        orth = float(np.linalg.norm(Q.T@Q - np.eye(n)))
        recon = float(np.linalg.norm(A64 - Q@np.diag(w.astype(np.float64))@Q.T) / max(np.linalg.norm(A64),1e-30))
        # λ 与 numpy golden 比
        wg,_ = np.linalg.eigh(Aeff)
        dlam = float(np.abs(w.astype(np.float64) - wg.astype(np.float64)).max())
        asc = bool(np.all(np.diff(w) >= 0))
        ok = (orth <= 1e-4) and (recon <= 1e-4) and (dlam <= 1e-4) and asc
        print(f" n={n:3d} t={t}: orth={orth:.3e} recon={recon:.3e} dlam={dlam:.3e} asc={asc}  {'PASS' if ok else 'FAIL'}")
