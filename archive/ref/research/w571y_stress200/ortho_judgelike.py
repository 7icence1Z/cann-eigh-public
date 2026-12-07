#!/usr/bin/env python3
"""W571y_N2UB_CLUSTER_ORTHO 用：**「判题数据像什么样」的对抗实验**。

W571y_JUDGE_DATA_RISK §1.4 的推论：题面保证 min gap >= 1e-4*||A||_2，
而 iid 随机对称阵的 min gap 典型量级只有 ~1e-4*||A||_2 的一半 ⇒
出题人若用拒绝采样，留下的数据里 min gap 会**贴着** 1e-4*||A||_2。

本脚本直接造这类矩阵，量三件事：
  (a) occ② 到底有多大（要不要修）
  (b) 门控候选量的取值（会不会误开）
       r_min  = min_j (W[j+1]-W[j]) / (W[n-1]-W[0])
       r_run  = eps=1e-3 判据下最长的连续簇长度（复用 kInvitClusEps）
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_stress200")

import hs571y as H          # noqa: E402
import s2lib as S           # noqa: E402

EXE = None


def gate_stats(W, eps=1.0e-3):
    """门控候选量。只用 kernel 自己输出的 W（= 已排序特征值）。"""
    w = np.asarray(W, np.float64).ravel()
    n = w.size
    width = w[-1] - w[0]
    if not (width > 0):
        width = 1.0
    d = np.diff(w)
    rmin = float(d.min() / width)
    # 最长连续「相邻间隙 < eps*width」的 run（簇长度 = run+1）
    thr = eps * width
    best = 1
    cur = 1
    for i in range(n - 1):
        if d[i] < thr:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return rmin, best, width


def fam_iid_sym(n, seed):
    """iid 均匀 [-1,1] 对称阵（题面允许的 range 用法）。"""
    rng = np.random.default_rng(seed)
    M = rng.uniform(-1.0, 1.0, (n, n))
    A = (M + M.T) * 0.5
    return A.astype(np.float32)


def fam_reject(n, seed, gapmin, tries=400):
    """拒绝采样：只收 min adjacent gap >= gapmin*||A||_2 的样本。"""
    for t in range(tries):
        A = fam_iid_sym(n, seed * 100003 + t)
        lam = np.linalg.eigvalsh(np.asarray(A, np.float64))
        norm2 = float(np.max(np.abs(lam)))
        g = float(np.min(np.diff(lam)))
        if g >= gapmin * norm2:
            return A, g / norm2, t + 1
    return None, None, tries


def one(a):
    exe, kind, n, gapmin, seed = a
    try:
        if kind == "rej":
            A, rg, tries = fam_reject(n, seed, gapmin)
            if A is None:
                return dict(kind=kind, n=n, gapmin=gapmin, seed=seed, err="reject failed")
        else:
            A, rg, tries = fam_iid_sym(n, seed), None, 1
        r = S.measure(exe, A, 0)
        j, oc = r["j"], r["oc"]
        rmin, run, width = gate_stats(r["W"])
        return dict(kind=kind, n=n, gapmin=gapmin, seed=seed, tries=tries,
                    real_min_gap=rg, occ2=oc["orth"], occ_lam=oc["lam"],
                    occ_recon=oc["recon"], r_min=rmin, r_run=run, width=width)
    except Exception as e:
        return dict(kind=kind, n=n, gapmin=gapmin, seed=seed, err=repr(e)[:200])


def main():
    global EXE
    EXE = str(H.build(H.HERE / "var_orig", 1))
    print("md5", H.md5f(H.HERE / "var_orig" / "linalg_eigh.cpp"), flush=True)
    cells = []
    for n in (128, 192, 200):
        for s in range(4):
            cells.append((EXE, "iid", n, 0.0, s))
    for n in (128, 192, 200):
        for s in range(6):
            cells.append((EXE, "rej", n, 1e-4, s))
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows = list(ex.map(one, cells, chunksize=1))
    for r in rows:
        if r.get("err"):
            print("ERR", r, flush=True)
    rows = [r for r in rows if not r.get("err")]
    print("%-4s %-4s %3s %10s %8s %8s %10s %6s"
          % ("kind", "n", "s", "min_gap", "occ2", "r_min", "r_run", "tries"))
    for r in sorted(rows, key=lambda z: (z["kind"], z["n"], z["seed"])):
        print("%-4s %-4d %3d %10s %8.3f %8.2e %10d %6d"
              % (r["kind"], r["n"], r["seed"],
                 ("%.2e" % r["real_min_gap"]) if r["real_min_gap"] else "-",
                 r["occ2"], r["r_min"], r["r_run"], r["tries"]), flush=True)
    (S.LOG / "ortho_judgelike.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("saved")


if __name__ == "__main__":
    main()
