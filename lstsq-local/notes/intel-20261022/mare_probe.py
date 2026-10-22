# -*- coding: utf-8 -*-
"""P0-1：用 f64 golden 与 f32 实现的逐元素相对误差，检验「MARE 超阈 ⇒ 整 case 0」的可行性。

判据对照（阈值取 CANN 官方 fp32 档）：
  MERE_THR = 1.22e-4     (2^-13)
  MARE_THR = 1.22e-3     (10x)

三种输入分布：
  int    — np.random.randint(1,11)（官方 ops-solver gen_data 惯例）
  gauss  — 标准正态
  cond   — 对数均匀奇异值，cond=1e2（numpy_ref 惯例）

三种判据：
  P1 raw-MARE   : max(|d|/|g|)           无保护
  P2 guard-MARE : max(|d|/max(|g|,eps))  eps=1e-6
  P3 MERE       : mean(|d|/|g|)

输出：每个 (n,k,dist) 的 min|g|、P1/P2/P3、超阈元素位置。
"""
import sys
sys.path.insert(0, "/tmp/pylibs")
sys.path.insert(0, "/home/wzh/go/cannjudge/lstsq/local")

import numpy as np
from py_qr import householder_lstsq

MERE_THR = 1.22e-4
MARE_THR = 1.22e-3


def gen(n, k, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "int":
        A = rng.integers(1, 11, size=(n, n)).astype(np.float64)
        B = rng.integers(1, 11, size=(n, k)).astype(np.float64)
    elif kind == "gauss":
        A = rng.standard_normal((n, n))
        B = rng.standard_normal((n, k))
    else:  # cond
        q1, _ = np.linalg.qr(rng.standard_normal((n, n)))
        q2, _ = np.linalg.qr(rng.standard_normal((n, n)))
        s = np.logspace(0.0, -2.0, n)
        A = (q1 * s) @ q2.T
        B = rng.standard_normal((n, k))
    return A, B


def metrics(g, x, eps=1e-6):
    d = np.abs(x - g)
    ag = np.abs(g)
    raw = d / np.where(ag == 0, 1e-300, ag)
    guard = d / np.maximum(ag, eps)
    return {
        "P1_raw_mare": float(raw.max()),
        "P2_guard_mare": float(guard.max()),
        "P3_mere": float(guard.mean()),
        "min_abs_g": float(ag.min()),
        "max_abs_g": float(ag.max()),
        "n_over_MARE": int((raw > MARE_THR).sum()),
        "n_over_guardMARE": int((guard > MARE_THR).sum()),
        "n_over_MERE": int((guard > MERE_THR).sum()),
        "argmax": int(np.argmax(raw)),
        "g_at_argmax": float(g.reshape(-1)[int(np.argmax(raw))]),
    }


def main():
    print(f"MERE_THR={MERE_THR:g}  MARE_THR={MARE_THR:g}")
    hdr = (f"{'n':>4}{'k':>3}{'dist':>7}{'min|g|':>11}{'max|g|':>9}"
           f"{'P1raw':>10}{'P2guard':>10}{'P3MERE':>10}"
           f"{'#raw>':>7}{'#gd>':>6}{'g@argmax':>11}")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for n in (16, 64, 256):
        for k in (1, 2, 4):
            for kind in ("int", "gauss", "cond"):
                A, B = gen(n, k, kind, seed=1000 + n + k)
                g, _ = householder_lstsq(A, B, np.float64)
                x, _ = householder_lstsq(A, B, np.float32)
                xa, _ = householder_lstsq(A, B, np.float32, np.float64)
                m = metrics(g, x)
                ma = metrics(g, xa)
                print(f"{n:>4}{k:>3}{kind:>7}{m['min_abs_g']:>11.3e}{m['max_abs_g']:>9.3e}"
                      f"{m['P1_raw_mare']:>10.2e}{m['P2_guard_mare']:>10.2e}{m['P3_mere']:>10.2e}"
                      f"{m['n_over_MARE']:>7}{m['n_over_guardMARE']:>6}{m['g_at_argmax']:>11.3e}")
                rows.append(dict(n=n, k=k, dist=kind, f32=m, f32acc64=ma))

    print("\n=== 汇总：P1(raw MARE) 超阈的组数 ===")
    for key in ("P1_raw_mare", "P2_guard_mare", "P3_mere"):
        over = [r for r in rows if r["f32"][key] > (MARE_THR if "mare" in key else MERE_THR)]
        print(f"{key:<14} 超阈 {len(over):>2}/{len(rows)} 组")

    print("\n=== 细节：P1 最大的 5 组 ===")
    for r in sorted(rows, key=lambda x: -x["f32"]["P1_raw_mare"])[:5]:
        f = r["f32"]
        print(f"  n={r['n']:<4}k={r['k']} {r['dist']:<6} P1={f['P1_raw_mare']:.3e} "
              f"#over={f['n_over_MARE']:<3} g@argmax={f['g_at_argmax']:.3e} min|g|={f['min_abs_g']:.3e}")

    print("\n=== f32acc64（双字累加）是否改善 P1 ===")
    imp = sum(1 for r in rows if r["f32acc64"]["P1_raw_mare"] < r["f32"]["P1_raw_mare"])
    print(f"  改善 {imp}/{len(rows)} 组")


if __name__ == "__main__":
    main()
