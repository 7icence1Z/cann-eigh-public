import sys, pathlib
sys.path.insert(0, '/home/wzh/go/verimode3/instances/VP-511/evidence')
import gen_svd as G
import numpy as np

CONDS = [40, 42, 45, 48, 50, 55]
out = pathlib.Path('/tmp/vm3-VP-511-data/scan2')
(out / 'data').mkdir(parents=True, exist_ok=True)
lines = []
for name, m, n, k, batch in G.SHAPES:
    rcond = G.EPS32 * max(m, n)
    for cond in CONDS:
        for seed in G.SEEDS:
            A, B = G.gen_ab(m, n, k, batch, cond, seed)
            Xg = np.empty((batch, n, k), dtype=np.float32)
            Xs = np.empty((batch, n, k), dtype=np.float32)
            for b in range(batch):
                x, s, r, info = G.sgelsd32(A[b], B[b], -1.0)
                Xg[b] = x[:n, :k]
                xs, ss, rk, info2 = G.sgesdd32(A[b], B[b], rcond)
                Xs[b] = xs
            p = out / 'data' / f'{name}_c{cond:g}_{seed}.bin'
            with open(p, 'wb') as f:
                np.array([m, n, k, batch], dtype=np.int32).tofile(f)
                A.tofile(f); B.tofile(f)
                Xg.tofile(f); Xg.tofile(f); Xs.tofile(f); Xg.tofile(f); Xg.tofile(f)
            lines.append(f'{name} {m} {n} {k} {batch} {seed} {cond:g} {p}')
(out / 'cases.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print("cases", len(lines))
