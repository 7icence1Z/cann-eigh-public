#!/usr/bin/env python3
"""Step 3：修好后的失败率（构造 2-簇 + 普通随机矩阵），orig vs fix 并排。

判据口径（题面 score_mode=1）：
  lam / orth / recon 三条 occ = 实测/1e-4，任一 > 1 或出现 NaN/Inf ⇒ 该格失败（平台该 tc 判 WA）。

用法： py -3 step3_rates.py [seeds] [n 列表]
"""
import sys
from pathlib import Path
import numpy as np
import k2lib as K

HERE = Path(__file__).resolve().parent


def sweep(exe, fam, n, seeds, gaps=None):
    out = []
    for s in range(seeds):
        g = None
        if gaps is not None:
            g = gaps[s % len(gaps)]
        A, info = K.fam(fam, n, 5000 + s, gap=g)
        _, W, V, _ = K.run(exe, A, 0)
        km, runs = K.kmax_of(W[0])
        r = K.judge(A, 0, W[0], V[0])
        o = (r["lam"] / K.TOL, r["orth"] / K.TOL, r["recon"] / K.TOL)
        bad = (not r["fin"]) or max(o) > 1.0
        out.append(dict(seed=s, kmax=km, info=info, occ=o, bad=bad, orth=r["orth"],
                        lam=r["lam"], fin=r["fin"]))
    return out


def summ(rows):
    nf = sum(1 for r in rows if r["bad"])
    nan = sum(1 for r in rows if not r["fin"])
    wl = max(r["occ"][0] for r in rows)
    wo = max(r["occ"][1] for r in rows)
    wr = max(r["occ"][2] for r in rows)
    k2 = sum(1 for r in rows if r["kmax"] >= 2)
    return nf, nan, wl, wo, wr, k2


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "15,16,50,64").split(",")]
    exes = {v: K.build(HERE / v) for v in ("var_orig", "var_fix")}
    gaps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]   # 对数网格循环取
    print(f"seeds/组合 = {seeds}   构造簇 gap 网格 = {gaps}\n")
    hdr = (f"{'家族':10s} {'n':>4} {'seeds':>5} {'kmax>=2':>7} | "
           f"{'orig 失败':>9} {'fix 失败':>8} | {'orig orth occ':>13} {'fix orth occ':>13} | "
           f"{'orig lam occ':>12} {'fix lam occ':>12} | {'orig recon':>10} {'fix recon':>10}")
    print(hdr); print("-" * len(hdr))
    tot = {v: [0, 0] for v in exes}
    for fam in ("clu2", "rand2"):
        for n in ns:
            rs = {}
            for v, e in exes.items():
                rs[v] = sweep(e, fam, n, seeds, gaps if fam == "clu2" else None)
            a = summ(rs["var_orig"]); b = summ(rs["var_fix"])
            tot["var_orig"][0] += a[0]; tot["var_orig"][1] += seeds
            tot["var_fix"][0] += b[0];  tot["var_fix"][1] += seeds
            print(f"{fam:10s} {n:>4} {seeds:>5} {b[5]:>7} | {a[0]:>9} {b[0]:>8} | "
                  f"{a[3]:>13.3g} {b[3]:>13.3g} | {a[2]:>12.3g} {b[2]:>12.3g} | "
                  f"{a[4]:>10.3g} {b[4]:>10.3g}")
            if fam == "clu2" and a[0]:
                worst = [r for r in rs["var_orig"] if r["bad"]]
                print(f"            └ orig 失败样例: " +
                      "; ".join(f"seed={r['seed']} {r['info']} kmax={r['kmax']} "
                                f"||VtV-I||F={r['orth']:.3g}" for r in worst[:6]))
    print("-" * len(hdr))
    for v, (f, t) in tot.items():
        print(f"{v:10s} 总失败 {f}/{t} = {100.0*f/t:.1f}%")


if __name__ == "__main__":
    main()
