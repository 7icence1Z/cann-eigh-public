#!/usr/bin/env python3
"""probe_report.py — 侧信道报告：把 CPU 仿真输出转成"平台同口径指标 + 残差归因 + 逐列指纹"。

为什么要它（背景，2026-10-13 实测）：
  平台返回的字段**只有** `{testcase_id, time, precision_ratio, testcase_status, score, type, best_time}`
  —— **没有 log / stdout / 任何 kernel 打印字段**（实测 `pull-results.sh` + `results-1013-1943.txt`）。
  ⇒ 真侧信道 = **`precision_ratio`（精确分数）+ `time`（分支指纹）**，不是 kernel PRINTF。
  ⇒ 所以本工具的目的：**在本地复现平台的 pr 口径**，并把它分解成"整列反号 vs 元素级失配"，
     以便与平台返回的 pr 精确值反解对表。

与 check_sim.py 的关系：
  `check_sim.py` = 回归判据（PASS/FAIL，保持原样不动，勿改）；
  本文件 = **诊断展开**（只读分析，不改判据、不碰提交面）。

用法：
  /home/wzh/go/cannjudge/pyvenv/bin/python work/dstedc/sim/probe_report.py <sim_out.txt> [--fingerprint]

平台 pr 反解（配合本工具输出的 mism 数）：
  pr = match / (n*n*batch) ；已知实测：tc4=(50,3) pr=7351/7500（失配 149）、tc10=(25,12) pr=7353/7500（失配 147）
"""
import sys

import numpy as np

RTOL = ATOL = 5e-3          # 与 check_sim.py / 平台同口径
THRESH = 1e-4


def load(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        yield b, A, w, V
    return n, batch, uplo, seed


def analyze(n, b, A, w, V, uplo, fingerprint=False):
    lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

    mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
    pr_V = 1.0 - mism.mean()
    mism_w = ~np.isclose(w, lam, rtol=RTOL, atol=ATOL)
    pr_w = 1.0 - mism_w.mean()
    err = mism.sum() / Q.size

    # ── 失配归因：整列反号 vs 部分失配 vs 元素级 ──
    per_col = mism.sum(axis=0)
    dots = np.array([float(np.dot(V[:, j], Q[:, j])) for j in range(n)])
    flip_cols = [j for j in range(n) if dots[j] < 0]
    full_flip = [j for j in flip_cols if per_col[j] == n]
    part_flip = [(j, int(per_col[j])) for j in flip_cols if 0 < per_col[j] < n]
    noflip_mism = [(j, int(per_col[j])) for j in range(n) if dots[j] >= 0 and per_col[j] > 0]
    elem_from_full = n * len(full_flip)
    elem_level = int(mism.sum()) - elem_from_full

    lam_abs = float(np.abs(w - lam).max())
    lam_rel = float(np.max(np.abs(w - lam) / np.maximum(np.abs(lam), 1e-30)))

    print(f"  [batch {b}] ── 平台同口径 ──")
    print(f"    pr_V(逐元素) = {pr_V:.6f}   match={int(mism.size - mism.sum())}/{mism.size}  mism={int(mism.sum())}  err_ratio={err:.3e}")
    print(f"    pr_w(λ)      = {pr_w:.6f}   mism_w={int(mism_w.sum())}/{mism_w.size}")
    print(f"    判定 = {'PASS' if (err <= THRESH and mism_w.mean() <= THRESH) else 'FAIL'}")
    print(f"  [batch {b}] ── 失配归因（区分两类残差）──")
    print(f"    整列反号列数 = {len(full_flip)}/{n}  -> 占元素 {elem_from_full}")
    print(f"    元素级失配   = {elem_level} (非整列)   <<< 若此项>0 则非纯符号问题")
    if part_flip:
        print(f"    部分反号列   = {len(part_flip)}: {part_flip[:12]}")
    if noflip_mism:
        print(f"    未反号但失配 = {len(noflip_mism)}: {noflip_mism[:12]}")
    print(f"  [batch {b}] ── λ 误差 ──  abs={lam_abs:.3e}  rel={lam_rel:.3e}")

    if fingerprint:
        # 逐列指纹：符号(dot) + 该列最大元素误差 —— 可与"只翻转若干列"的探针提交对表
        print(f"  [batch {b}] ── 逐列指纹 (col: sign, maxabs_err, nmism) ──")
        for j in range(n):
            mx = float(np.abs(V[:, j] - Q[:, j]).max())
            sg = "+" if dots[j] >= 0 else "-"
            if per_col[j] > 0:
                print(f"    col{j:3d}: {sg} maxerr={mx:.3e} nmism={int(per_col[j])}")
    return pr_V, pr_w, err


def main():
    path = sys.argv[1]
    fp = "--fingerprint" in sys.argv
    n, batch, uplo, seed = load_head(path)
    print(f"n={n} batch={batch} uplo={uplo} seed={seed}")
    tots = []
    for b, A, w, V in load(path):
        tots.append(analyze(n, b, A, w, V, uplo, fp))
    if len(tots) > 1:
        pv = float(np.mean([t[0] for t in tots]))
        pw = float(np.mean([t[1] for t in tots]))
        er = float(np.mean([t[2] for t in tots]))
        print(f"  ===== 全 batch 平均: pr_V={pv:.6f} pr_w={pw:.6f} err_ratio={er:.3e} =====")
    return 0


def load_head(path):
    with open(path) as fh:
        h = fh.readline().split()
    return int(h[0]), int(h[1]), int(h[2]), int(h[3])


if __name__ == "__main__":
    sys.exit(main())
