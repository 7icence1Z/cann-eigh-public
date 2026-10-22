#!/usr/bin/env python3
"""VP-501 J1: 生成 cond<=1e3 的 lstsq 数据（f64 生成，按平台 total=n*k*batch 反推 6 组 shape）。

shape 反推表（**假设**，非结论；约束 m<=1024,n<=512,k<=64,batch<=32,m>=n）：
  total= 64 -> m= 32, n= 16, k=4, batch=1
  total=512 -> m= 64, n= 32, k=8, batch=2
  total=3072-> m=512, n=256, k=4, batch=3   (W21 已验证 512x256x4x3)
  total= 45 -> m= 30, n= 15, k=3, batch=1
  total=300 -> m=100, n= 50, k=3, batch=2
  total=2400-> m=300, n=200, k=4, batch=3
其中 3072 另有敏感性分解 n=384,k=4,batch=2,m=768 (shape id t3072b)，仅 seed=7 跑。

用法: python3 matrices.py [out.npz]
"""
import json
import sys

import numpy as np

SHAPES = [
    # id,      total, m,   n,   k, batch
    ("t64",    64,   32,  16,  4, 1),
    ("t512",   512,  64,  32,  8, 2),
    ("t3072",  3072, 512, 256, 4, 3),
    ("t45",    45,   30,  15,  3, 1),
    ("t300",   300,  100, 50,  3, 2),
    ("t2400",  2400, 300, 200, 4, 3),
]
SENS_SHAPES = [
    ("t3072b", 3072, 768, 384, 4, 2),   # shape 敏感性对照
]
SEEDS = [1, 20261017, 42]
EXTRA_SEEDS = [7]


def gen_A(rng, m, n, cond_max=1e3):
    """A = U diag(s) V^T, 正交 U/V, log-uniform s ∈ [1/cond_max, 1] => cond(A)=1e3。"""
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = 10.0 ** rng.uniform(-np.log10(cond_max), 0.0, size=n)
    A = (U * s) @ V.T
    return A


def main(out="matrices.npz"):
    store = {}
    meta = []
    for extra in (False, True):
        seeds = EXTRA_SEEDS if extra else SEEDS
        shapes = SHAPES + (SENS_SHAPES if extra else [])
        for sid, total, m, n, k, batch in shapes:
            for seed in seeds:
                rng = np.random.default_rng(seed * 1000 + total + (7 if extra else 0))
                As, Bs, conds = [], [], []
                for b in range(batch):
                    A = gen_A(rng, m, n)
                    B = rng.standard_normal((m, k))
                    tries = 0
                    while (not np.isfinite(A).all()) or np.linalg.cond(A) > 1e3:
                        A = gen_A(rng, m, n)
                        tries += 1
                        if tries > 20:
                            raise RuntimeError("cond retry exhausted")
                    conds.append(float(np.linalg.cond(A)))
                    As.append(A)
                    Bs.append(B)
                key = f"{sid}_s{seed}"
                store[key + "_A"] = np.array(As)
                store[key + "_B"] = np.array(Bs)
                meta.append(dict(key=key, sid=sid, total=total, m=m, n=n, k=k,
                                 batch=batch, seed=seed, extra=extra,
                                 cond_max=max(conds), cond_min=min(conds),
                                 nkbatch=n * k * batch))
                assert n * k * batch == total, (sid, n * k * batch, total)
    np.savez_compressed(out, **store)
    with open("matrices_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    for r in meta:
        print(f"{r['key']:14s} total={r['total']:5d} m={r['m']:4d} n={r['n']:4d} "
              f"k={r['k']:2d} b={r['batch']:2d} cond=[{r['cond_min']:.3g},{r['cond_max']:.3g}]"
              f"{' EXTRA' if r['extra'] else ''}")
    print(f"TOTAL groups={len(meta)}  out={out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "matrices.npz")
