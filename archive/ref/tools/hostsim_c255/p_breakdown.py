# -*- coding: utf-8 -*-
"""p_breakdown.py -- 拆解 fp32 Sturm 二分 + 位移反迭代路线在 n=256 上的 occ2=1.8e5。

这条路线**不是** pkg_vT kernel 在 n=256 上跑的东西（那个走 Cuppen D&C，见
k_sweep.py），而是 W571y_DC_FP32.md §0.6 里给出 1.8e5 的那套 fp32 管线
（ref/tools/sturm_acc/sturm_lib.py + ref/tools/dc_fp32/dc32lib.py）。

本脚本只读那两个库（sys.dont_write_bytecode = True，不在源目录留 __pycache__），
所有输出打屏。

判据口径（与 tools/hostsim/judge.py:71-73 一致）：
  o1 = max |lam-w_ref| / (1e-4 + 1e-4|w_ref|)                  <= 1 pass
  o2 = ||V^T V - I||_F / 1e-4                                  <= 1 pass
  o3 = ||A - V Lam V^T||_F / (1e-4 * ||A||_F)                  <= 1 pass

用法（在 D:\\cann2026\\ref\\tools\\hostsim_c255 下，务必 PYTHONUTF8=1）：
  py -3 p_breakdown.py summary --n 256 --seeds 2 --R 8
  py -3 p_breakdown.py ablate  --n 256 --seed 0 --R 8
  py -3 p_breakdown.py gram    --n 256 --seed 0 --R 8
  py -3 p_breakdown.py det     --n 256 --seed 0 --R 8 --reps 20
  py -3 p_breakdown.py nscan   --ns 64,96,128,160,192,200,224,256 --seeds 1 --R 8
  py -3 p_breakdown.py layers  --n 256 --seed 0 --R 8
"""
import argparse
import sys

sys.dont_write_bytecode = True

import numpy as np

DC = r"D:\cann2026\ref\tools\dc_fp32"
ST = r"D:\cann2026\ref\tools\sturm_acc"
for _p in (DC, ST):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import dc32lib as D          # noqa: E402
import sturm_lib as L        # noqa: E402


# ---------------------------------------------------------------- 问题构造
def prob_from(n, family, seed):
    """与 exp_e_dc_vs_sturm.py 完全同一份数据与三对角化。"""
    A32, Aeff = D.make_A(n, family, seed)
    w_ref = D.reference(Aeff)
    d32, e32, Q32 = D.householder_tridiag(A32, D.F32)
    d64, e64, Q64 = D.householder_tridiag(A32, D.F64)
    wr, Vr = np.linalg.eigh(np.asarray(Aeff, dtype=np.float64))
    return dict(family=family, n=n, seed=seed, A32=A32, A=Aeff, w_ref=w_ref,
                V_ref=Vr, d32=d32, e32=e32, Q32=Q32, d64=d64, e64=e64, Q64=Q64)


def run(prob, R=8, iters=2, ortho="gs2", post_gs=0, lam_mode="bisect",
        start="rand", seed=0, sort_out=False, clamp=False, rayleigh=True):
    lam, V, info = L.solve(prob, R=R, iters=iters, ortho=ortho, post_gs=post_gs,
                           lam_mode=lam_mode, start=start, seed=seed,
                           sort_out=sort_out, clamp=clamp, rayleigh_q=rayleigh)
    if V is None:
        return lam, None, (float("nan"),) * 4 + (0,)
    o1, o2, o3, rel = L.metrics(prob, lam, V)
    dup = L.dup_count(prob, V)
    return lam, V, (o1, o2, o3, rel, dup)


def solve_hooked(prob, R=8, iters=2, shift_rel=1e-5, ortho="gs2", lam_mode="bisect",
                 start="rand", seed=0, dtype=None):
    """sturm_lib.solve 的逐行等价副本，但把 Q / Y / V 三层都留下来，
    以回答“正交性是在哪一层烂掉的”。"""
    dt = np.dtype(dtype) if dtype is not None else np.dtype(np.float32)
    cast = dt.type
    d = prob["d32"].astype(dt); e = prob["e32"].astype(dt); Q = prob["Q32"].astype(dt)
    n = d.size
    glo, ghi = L.gershgorin(d, e)
    if lam_mode == "exact":
        lam = prob["w_ref"].astype(dt)
    else:
        lam, lo, hi = L.sturm_bisect(d, e, R, glo, ghi)
    rng = np.random.default_rng(np.random.SeedSequence([991, prob["n"], prob["seed"], int(seed)]))
    X = L._start_matrix(n, dt, start, rng)
    sgn = np.ones(n, dtype=dt)
    for _ in range(int(iters)):
        sig = lam + sgn * (cast(1.0) + np.abs(lam)) * cast(shift_rel)
        Y = L._normalize_cols(L.thomas_solve(d, e, sig, X))
        lam = L.rayleigh(d, e, Y)
        X = Y
    Y = L.gram_schmidt(Y, {"none": 0, "gs1": 1, "gs2": 2}.get(ortho, 2))
    lam = L.rayleigh(d, e, Y)
    V = (Q @ Y).astype(np.float32)
    return lam, Y, V, Q


def _orth(v):
    """||U^T U - I||_F"""
    U = np.asarray(v, dtype=np.float64)
    return float(np.linalg.norm(U.T @ U - np.eye(U.shape[0]), "fro"))


# ---------------------------------------------------------------- 结构分析
def gram_report(prob, lam, V, tag, thr=0.1):
    """任务书 §3 的四件事：max|G-I|、超标对、该对的 lambda 间隔、超标对数与其间隔分布。"""
    n = prob["n"]
    w = np.asarray(prob["w_ref"], dtype=np.float64)
    Vl = np.asarray(V, dtype=np.float64)
    G = Vl.T @ Vl
    d = np.abs(np.diag(G) - 1.0)
    off = np.abs(G - np.diag(np.diag(G)))
    iu = np.triu_indices(n, 1)
    offv = off[iu]
    k = int(np.argmax(offv))
    i, j = int(iu[0][k]), int(iu[1][k])

    C = np.abs(np.asarray(prob["V_ref"], dtype=np.float64).T @ Vl)
    owner = np.argmax(C, axis=0)

    gap = abs(w[owner[i]] - w[owner[j]])
    hop = abs(lam[i] - lam[j])
    big = offv > thr
    pairs = np.array([(int(a), int(b)) for a, b in zip(iu[0][big], iu[1][big])], dtype=int)
    if pairs.size:
        gp = np.array([abs(w[owner[a]] - w[owner[b]]) for a, b in pairs])
        lp = np.array([abs(lam[a] - lam[b]) for a, b in pairs])
    else:
        gp = lp = np.zeros(0)

    print("\n---- gram %s ----" % tag)
    print("  ||V^T V - I||_F      = %.3e   (o2 = %.3e)"
          % (np.linalg.norm(G - np.eye(n)),
             np.linalg.norm(G - np.eye(n)) / 1e-4))
    print("  max |G - I|          = %.3e   (off-diag 最大值在 (i,j)=(%d,%d))"
          % (max(float(d.max()), float(offv.max())), i, j))
    print("  |G_ij| @argmax       = %.3e ; |lambda_i-lambda_j| = %.3e ; |w_owner_i-w_owner_j| = %.3e"
          % (float(G[i, j]), hop, gap))
    print("  col norms: min %.3e  max %.3e  (应全为 1)"
          % (float(np.linalg.norm(Vl, axis=0).min()),
             float(np.linalg.norm(Vl, axis=0).max())))
    print("  worst diag |G_ii-1|   = %.3e  @ i=%d" % (float(d.max()), int(np.argmax(d))))
    print("  #|G_ij|>%.2g (i!=j)   = %d / %d 对 (%.2f%%)"
          % (thr, pairs.shape[0], iu[0].size, 100.0 * pairs.shape[0] / max(1, iu[0].size)))
    if gp.size:
        q = np.percentile(gp, [0, 10, 50, 90, 100])
        print("  这些对的 |w 间隔| : min %.3e p10 %.3e p50 %.3e p90 %.3e max %.3e" % tuple(q))
        ql = np.percentile(lp, [0, 10, 50, 90, 100])
        print("  这些对的 |输出 lambda 间隔|: min %.3e p10 %.3e p50 %.3e p90 %.3e max %.3e" % tuple(ql))
        allgap = np.sort(np.diff(np.sort(w)))
        print("  全谱相邻间隔(参考): min %.3e p50 %.3e ; max|w| = %.3e"
              % (float(allgap.min()), float(np.median(allgap)), float(np.abs(w).max())))
        print("  超标对里 间隔 <= 1e-3*max|w| 的占比 : %.0f%%"
              % (100.0 * np.mean(gp <= 1e-3 * float(np.abs(w).max()))))
    print("  重复列(owners 有重复)= %d" % (int(owner.size - np.unique(owner).size)))
    order = np.argsort(-offv)[:8]
    print("  top-8 |G_ij| 逐对明细 (i,j,|G_ij|,owner_i,owner_j,w gap,lam_i,lam_j,|dlam|):")
    for kk in order:
        a, b = int(iu[0][kk]), int(iu[1][kk])
        print("    (%3d,%3d) |G|=%.3e  own=%3d/%3d  wgap=%.3e  lam=%.6e/%.6e  dlam=%.3e"
              % (a, b, float(offv[kk]), int(owner[a]), int(owner[b]),
                 abs(w[owner[a]] - w[owner[b]]), float(lam[a]), float(lam[b]),
                 abs(lam[a] - lam[b])))
    return dict(G=G, owner=owner, pairs=pairs, gp=gp)


# ---------------------------------------------------------------- 子命令
def cmd_summary(a):
    fams = L.FAMILIES if a.family == "all" else a.family.split(",")
    print("# prototype fp32 Sturm+inviter: n=%d R=%d seeds=%d ortho=%s"
          % (a.n, a.R, a.seeds, a.ortho))
    print("%-10s %4s | %10s %10s %10s %6s %5s"
          % ("family", "seed", "o1(lambda)", "o2(orth)", "o3(res)", "rel", "dup"))
    for fam in fams:
        for s in range(a.seeds):
            p = prob_from(a.n, fam, s)
            lam, V, (o1, o2, o3, rel, dup) = run(p, R=a.R, ortho=a.ortho)
            print("%-10s %4d | %10.2e %10.2e %10.2e %6.1e %5d" % (fam, s, o1, o2, o3, rel, dup))


def cmd_ablate(a):
    fam, s = a.family, a.seed
    p = prob_from(a.n, fam, s)
    print("# ablate: n=%d family=%s seed=%d" % (a.n, fam, s))
    print("%-34s %10s %10s %10s %5s" % ("variant", "o1", "o2", "o3", "dup"))
    for R in (8, 12, 16, 24, 32):
        lam, V, (o1, o2, o3, rel, dup) = run(p, R=R)
        print("%-34s %10.2e %10.2e %10.2e %5d" % ("R=%d (bisect rounds)" % R, o1, o2, o3, dup))
    lam, V, (o1, o2, o3, rel, dup) = run(p, R=8, lam_mode="exact")
    print("%-34s %10.2e %10.2e %10.2e %5d" % ("lambda=exact(fp64) iters=2 gs2", o1, o2, o3, dup))
    for ortho, post in (("none", 0), ("gs1", 0), ("gs2", 0), ("gs2", 1), ("gs2", 2)):
        lam, V, (o1, o2, o3, rel, dup) = run(p, R=8, ortho=ortho, post_gs=post)
        print("%-34s %10.2e %10.2e %10.2e %5d"
              % ("R=8 ortho=%s post_gs=%d" % (ortho, post), o1, o2, o3, dup))
    lam, V, info = L.solve(p, R=8, iters=0)
    print("%-34s %10.2e %10s %10s %5s" % ("R=8 bisect-only (no vectors)", L.occ1(p, lam), "--", "--", "--"))
    lam, V, info = L.solve(p, R=24, iters=0)
    print("%-34s %10.2e %10s %10s %5s" % ("R=24 bisect-only (no vectors)", L.occ1(p, lam), "--", "--", "--"))
    for it in (1, 2, 3, 6):
        lam, V, (o1, o2, o3, rel, dup) = run(p, R=8, iters=it)
        print("%-34s %10.2e %10.2e %10.2e %5d" % ("R=8 iters=%d gs2" % it, o1, o2, o3, dup))


def cmd_gram(a):
    fam, s = a.family, a.seed
    p = prob_from(a.n, fam, s)
    for tag, kw in (("R=%d gs2 (出厂)" % a.R, dict(R=a.R)),
                    ("R=%d ortho=none" % a.R, dict(R=a.R, ortho="none")),
                    ("R=%d ortho=gs2 post_gs=1" % a.R, dict(R=a.R, post_gs=1)),
                    ("R=24 gs2", dict(R=24)),
                    ("lambda=exact gs2", dict(R=a.R, lam_mode="exact"))):
        lam, V, (o1, o2, o3, rel, dup) = run(p, **kw)
        print("\n[%s]  o1=%.2e o2=%.2e o3=%.2e dup=%d" % (tag, o1, o2, o3, dup))
        gram_report(p, lam, V, tag)


def cmd_det(a):
    fam, s = a.family, a.seed
    p = prob_from(a.n, fam, s)
    print("# determinism n=%d family=%s matrix_seed=%d R=%d" % (a.n, fam, s, a.R))
    for kind in ("rand", "pos", "alt", "lane", "kernel", "kernelhash"):
        reps = a.reps if kind == "rand" else 1
        o2s, o1s, o3s = [], [], []
        for k in range(reps):
            lam, V, (o1, o2, o3, rel, dup) = run(p, R=a.R, start=kind, seed=k)
            o1s.append(o1); o2s.append(o2); o3s.append(o3)
        o2s = np.array(o2s)
        print("  start=%-11s reps=%2d  o2: min %.3e  max %.3e  spread %.1fx   o1max %.2e  o3max %.2e"
              % (kind, reps, o2s.min(), o2s.max(), o2s.max() / max(o2s.min(), 1e-300),
                 max(o1s), max(o3s)))
    ref = [run(p, R=a.R, start="rand", seed=0)[2][1] for _ in range(3)]
    print("  同参数连跑 3 次 o2 = %s" % ", ".join("%.6e" % v for v in ref))


def cmd_nscan(a):
    ns = [int(t) for t in a.ns.split(",")]
    fams = L.FAMILIES if a.family == "all" else a.family.split(",")
    print("# prototype n-scan: R=%d seeds=%d (每格 = seeds 上的最大占用率)" % (a.R, a.seeds))
    print("%-10s %5s | %10s %10s %10s" % ("family", "n", "o1", "o2", "o3"))
    for fam in fams:
        for n in ns:
            m = [0.0, 0.0, 0.0]
            for s in range(a.seeds):
                p = prob_from(n, fam, s)
                _, _, (o1, o2, o3, rel, dup) = run(p, R=a.R)
                m = [max(m[0], o1), max(m[1], o2), max(m[2], o3)]
            flag = " <== o2>1" if m[1] > 1 else ""
            print("%-10s %5d | %10.2e %10.2e %10.2e%s" % (fam, n, m[0], m[1], m[2], flag))


def cmd_layers(a):
    fam, s = a.family, a.seed
    p = prob_from(a.n, fam, s)
    print("# 正交性分层: n=%d family=%s seed=%d" % (a.n, fam, s))
    print("%-40s %10s %10s %10s %10s" % ("variant", "Q层", "Y层(GS后)", "V=QY层", "o2"))
    cases = [("R=%d 出厂 gs2" % a.R, dict(R=a.R)),
             ("R=24 gs2", dict(R=24)),
             ("R=8 lambda=exact gs2", dict(R=a.R, lam_mode="exact")),
             ("R=24 lambda=exact gs2", dict(R=24, lam_mode="exact")),
             ("R=24 lambda=exact ortho=none", dict(R=24, lam_mode="exact", ortho="none")),
             ("R=24 lambda=exact fp64 求解", dict(R=24, lam_mode="exact", dtype=np.float64))]
    for tag, kw in cases:
        lam, Y, V, Q = solve_hooked(p, **kw)
        o2 = float(np.linalg.norm(np.asarray(V, np.float64).T @ np.asarray(V, np.float64)
                                  - np.eye(a.n), "fro") / 1e-4)
        print("%-40s %10.2e %10.2e %10.2e %10.2e" % (tag, _orth(Q), _orth(Y), _orth(V), o2))
    lam, Y, V, Q = solve_hooked(p, R=a.R)
    Vf = np.asarray(V, np.float64)
    nrm = np.linalg.norm(Vf, axis=0)
    Vn = Vf / np.where(nrm == 0, 1.0, nrm)
    V2 = L.gram_schmidt(Vn.astype(np.float32), 2).astype(np.float64)
    A = np.asarray(p["A"], np.float64)
    w = np.asarray(p["w_ref"], np.float64)
    print("  --- 修法 3 的直接形态：只救 Gram、不动 lambda ---")
    for tag, U in (("原始 V", Vf), ("V 两遍全量 MGS", V2)):
        o2 = np.linalg.norm(U.T @ U - np.eye(a.n), "fro") / 1e-4
        o3 = np.linalg.norm(A - (U * lam) @ U.T, "fro") / (1e-4 * np.linalg.norm(A, "fro"))
        o1 = float(np.max(np.abs(lam - w) / (1e-4 + 1e-4 * np.abs(w))))
        print("  %-24s o1=%.2e o2=%.2e o3=%.2e" % (tag, o1, o2, o3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("summary", "ablate", "gram", "det", "nscan", "layers"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--ns", default="64,96,128,160,192,200,224,256")
    ap.add_argument("--family", default="random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--R", type=int, default=8)
    ap.add_argument("--ortho", default="gs2")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    {"summary": cmd_summary, "ablate": cmd_ablate, "gram": cmd_gram,
     "det": cmd_det, "nscan": cmd_nscan, "layers": cmd_layers}[a.cmd](a)


if __name__ == "__main__":
    main()
