"""gen_cases.py -- eigh 泛化用例生成器。

覆盖面（对齐 tasks-pi.md 要求）：
  - n=1 / n 奇 / n 偶 / n=512 / n 非 32B 对齐（33、100）
  - batch=1 / batch=64（以及小 batch）
  - UPLO='L' / UPLO='U'
  - 未选中三角注入垃圾大值 1e30（float32 可精确表示）
  - 特征值近简并：间隔 ≈ 1e-4*||A||，构造方式 = 对角 + 小扰动（对角阵 D 加
    谱范数受控的对称小扰动，扰动 ≪ 间隔，故最小间隔仍 ≈ 1e-4*||A||）

输出：ref/cases/*.npz（键：A=float32[batch,n,n], uplo=str）
      ref/cases/manifest.json（每例 n/batch/uplo/是否对齐/构造方式/heavy 标记）
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES_DIR = HERE / "cases"
GAP_REL = 1e-4          # 近简并相对间隔
GARBAGE = 1.0e30        # 未选中三角的垃圾大值


def rand_sym(n, batch, rng, scale=1.0):
    """随机对称矩阵， entries ~ N(0, scale^2/n)（谱半径 ~ 2*scale）。float64。"""
    R = rng.standard_normal((batch, n, n))
    S = (R + R.swapaxes(-1, -2)) / 2.0
    return S * (scale / np.sqrt(n))


def degenerate_diag_perturb(n, batch, rng, scale=1.0, gap_rel=1.3e-4):
    """近简并谱：A = diag(lam) + E，lam 相邻间隔 = gap_rel*scale，
    E 的 Frobenius 范数 = 1.5e-5*scale（谱范数 <= 同值）。

    Weyl 定理：最小间隔 >= gap - 2||E||_2 >= 1.3e-4 - 3e-5 = 1.0e-4*||A||_2，
    恰好满足题面 "最小间隔 >= 1e-4*||A_eff||_2" 的下界；同时 offdiag/||A||_F
    ≈ 1.5e-5/||A||_F > tol=1e-6（各 n 均成立），保证 Jacobi 真正开始旋转，
    而不是直接对角收敛（那样测试力度为零）。
    """
    gap = gap_rel * scale
    half = (n + 1) // 2
    lam = np.zeros(n)
    lam[0::2] = np.linspace(-scale, scale, half)
    if n // 2 > 0:
        lam[1::2] = np.linspace(-scale, scale, n // 2) + gap
    perm = rng.permutation(n)
    lam = lam[perm]

    alpha = 1.5e-5 * scale   # 扰动 Frobenius 范数
    out = np.empty((batch, n, n))
    for b in range(batch):
        R = rng.standard_normal((n, n))
        S = (R + R.T) / 2.0
        sF = np.linalg.norm(S, "fro")
        E = alpha * S / max(sF, 1e-300)
        out[b] = np.diag(lam) + E
    return out, float(lam.min()), float(lam.max())


def inject_garbage(A, uplo):
    """把未选中三角填成 1e30（就地修改副本）。"""
    A = A.copy()
    n = A.shape[-1]
    b = A.shape[0] if A.ndim == 3 else 1
    if uplo == "L":
        iu, ju = np.triu_indices(n, 1)
        A[..., iu, ju] = GARBAGE
    else:
        il, jl = np.tril_indices(n, -1)
        A[..., il, jl] = GARBAGE
    return A


# --------------------------------------------------------------- 用例清单
# kind: random | degenerate ；garbage: 未选中三角注入 1e30 ；heavy: 大用例
SPECS = [
    # -- 基础覆盖：n=1 / 奇 / 偶 / 小 batch --
    dict(name="n001_b01_L_random",            n=1,   batch=1,  uplo="L", kind="random"),
    dict(name="n003_b01_L_random_garbage",    n=3,   batch=1,  uplo="L", kind="random",     garbage=True),
    dict(name="n003_b01_U_random_garbage",    n=3,   batch=1,  uplo="U", kind="random",     garbage=True),
    dict(name="n004_b01_L_random",            n=4,   batch=1,  uplo="L", kind="random"),
    dict(name="n005_b01_U_random_garbage",    n=5,   batch=1,  uplo="U", kind="random",     garbage=True),
    dict(name="n007_b04_L_random_garbage",    n=7,   batch=4,  uplo="L", kind="random",     garbage=True),
    dict(name="n008_b64_L_random",            n=8,   batch=64, uplo="L", kind="random"),
    dict(name="n008_b64_U_random_garbage",    n=8,   batch=64, uplo="U", kind="random",     garbage=True),
    # -- 非 32B 对齐：n=33, n=100 --
    dict(name="n033_b01_L_random_garbage",    n=33,  batch=1,  uplo="L", kind="random",     garbage=True),
    dict(name="n033_b01_U_degenerate",        n=33,  batch=1,  uplo="U", kind="degenerate"),
    dict(name="n100_b08_L_degenerate_garbage", n=100, batch=8, uplo="L", kind="degenerate", garbage=True),
    dict(name="n100_b08_U_random",            n=100, batch=8,  uplo="U", kind="random"),
    # -- heavy：n=512（默认跳过，--full 全跑）--
    dict(name="n512_b01_L_random_garbage",    n=512, batch=1,  uplo="L", kind="random",     garbage=True, heavy=True),
    dict(name="n512_b01_U_degenerate",        n=512, batch=1,  uplo="U", kind="degenerate", heavy=True),
    dict(name="n512_b64_L_random_garbage",    n=512, batch=64, uplo="L", kind="random",     garbage=True, heavy=True),
    dict(name="n512_b64_U_degenerate",        n=512, batch=64, uplo="U", kind="degenerate", heavy=True),
]


def build(spec, seed_base=20261010):
    n, batch, uplo = spec["n"], spec["batch"], spec["uplo"]
    # 注意：必须用确定性哈希（zlib.crc32）；Python 内建 hash() 对 str 跨进程随机，
    # 会导致每次运行 gen_cases.py 生成不同的用例（不可复现）。
    seed = (seed_base + zlib.crc32(spec["name"].encode()) % 100000) & 0x7fffffff
    rng = np.random.default_rng(seed)
    extra = {}
    if spec["kind"] == "random":
        A64 = rand_sym(n, batch, rng)
    elif spec["kind"] == "degenerate":
        A64, lam_min, lam_max = degenerate_diag_perturb(n, batch, rng)
        extra["lambda_min"] = lam_min
        extra["lambda_max"] = lam_max
    else:
        raise ValueError(spec["kind"])
    A32 = A64.astype(np.float32)
    if spec.get("garbage"):
        A32 = inject_garbage(A32, uplo)
    return np.ascontiguousarray(A32), extra


def main():
    CASES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for spec in SPECS:
        A, extra = build(spec)
        fname = f"{spec['name']}.npz"
        np.savez_compressed(CASES_DIR / fname, A=A, uplo=np.array(spec["uplo"]))
        entry = dict(
            name=spec["name"], file=fname, n=spec["n"], batch=spec["batch"],
            uplo=spec["uplo"], kind=spec["kind"],
            garbage=bool(spec.get("garbage", False)),
            aligned=bool((spec["n"] * 4) % 32 == 0),   # 32B 对齐 ⇔ n%8==0
            heavy=bool(spec.get("heavy", False)),
            shape=list(A.shape), dtype=str(A.dtype),
            seed_note="default_rng(20261010 + crc32(name)%100000) — 跨进程可复现",
            **extra,
        )
        manifest.append(entry)
        print(f"[gen] {spec['name']:<32} shape={A.shape} uplo={spec['uplo']} "
              f"kind={spec['kind']} garbage={entry['garbage']} heavy={entry['heavy']}")
    (CASES_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[gen] {len(manifest)} cases -> {CASES_DIR}")
    print(f"[gen] manifest -> {CASES_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
