import sys, pathlib
sys.path.insert(0, '/home/wzh/go/verimode3/instances/VP-511/evidence')
import gen_svd as G
import numpy as np

CONDS = [35, 40, 45, 50, 60, 70, 80, 90]
out = pathlib.Path('/tmp/vm3-VP-511-data/scan')
(out / 'data').mkdir(parents=True, exist_ok=True)
lines = []
for name, m, n, k, batch in G.SHAPES:
    for cond in CONDS:
        for seed in G.SEEDS:
            A, B = G.gen_ab(m, n, k, batch, cond, seed)
            X = np.empty((batch, n, k), dtype=np.float32)
            for b in range(batch):
                x, s, r, info = G.sgelsd32(A[b], B[b], -1.0)
                assert info == 0
                X[b] = x[:n, :k]
            p = out / 'data' / f'{name}_c{cond:g}_{seed}.bin'
            with open(p, 'wb') as f:
                np.array([m, n, k, batch], dtype=np.int32).tofile(f)
                A.tofile(f); B.tofile(f)
                for _ in range(G.NGOLD):   # same sgelsd golden in every slot
                    X.tofile(f)
            lines.append(f'{name} {m} {n} {k} {batch} {seed} {cond:g} {p}')
(out / 'cases.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print("cases", len(lines))
