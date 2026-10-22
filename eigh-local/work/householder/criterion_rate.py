import numpy as np
from chain_fix import mk_R, solve_full
R = mk_R(53)
ok_sets = 0; sets = 0; flips_total = 0; cols_total = 0; worst = 0.0
for seed in range(200):
    rng = np.random.default_rng(1000 + seed)
    set_flips = 0
    for n in (8, 15, 16, 24):
        for t in range(3):
            Q0, _ = np.linalg.qr(rng.standard_normal((n, n)))
            A = Q0 @ np.diag(np.sort(rng.uniform(-9, 9, n))) @ Q0.T
            A = ((A + A.T) / 2.0).astype(np.float32).astype(np.float64)
            wg, Vg = np.linalg.eigh(A)
            w, V = solve_full(A, R)
            worst = max(worst, float(np.abs(w - wg).max()))
            f = sum(1 for j in range(n) if np.dot(V[:, j], Vg[:, j]) < 0)
            set_flips += f; cols_total += n
    sets += 1
    flips_total += set_flips
    ok_sets += (set_flips == 0)
print(f"判据组(n=8/15/16/24×3)零反号比例: {ok_sets}/{sets}；总反号列 {flips_total}/{cols_total}；λ最大差 {worst:.2e}")
