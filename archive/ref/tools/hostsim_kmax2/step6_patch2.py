#!/usr/bin/env python3
"""Step 6：修法(2) —— Sturm 段的符号保持相对地板，实测。

实现（var_fix2，只含修法 2，不含修法 1）：
  M1DSturmScan 里每算完一行主元立刻 `Adds(piv, piv, gF)`，gF = 1e-10 * max_i(|d_i| + rad_i)。
  下一行的除数因此永远不为 0 ⇒ e2/0 = inf、0/0 = NaN 不复存在；对 |piv| >> gF 的行相对扰动
  <= 1e-10，符号与 Sturm 计数不变。代价：每遍 +n 条向量语句（17 遍 ⇒ +17n）。

本脚本对家族 tomid（定向 0/0）、diag2、blkdiag、clu2、rand、zero、eye 对比
var_orig / var_fix2：λ 是否逐位相同、正交 occ、向量语句条数、Sturm 自检(lamOk)是否过。
用法： py -3 step6_patch2.py
"""
import sys
from pathlib import Path
import numpy as np
import k2lib as K

HERE = Path(__file__).resolve().parent

CASES = [("tomid", 64, 1), ("diag2", 64, 3), ("blkdiag", 64, 3), ("clu2", 64, 3),
         ("clu2", 50, 3), ("rand2", 64, 3), ("rand2", 50, 3), ("zero", 64, 1),
         ("eye", 64, 1), ("scaled", 64, 2)]


def lamok(err):
    for l in err.splitlines():
        if "lamOk=" in l:
            return int(l.split("lamOk=")[1].split()[0])
    return None


def main():
    eo = K.build(HERE / "var_orig")
    e2 = K.build(HERE / "var_fix2")
    d2 = K.build(HERE / "var_dbg2")
    hdr = (f"{'族':>8} {'n':>4} {'seed':>4} | {'lamOk 原':>8} {'lamOk 修2':>9} | "
           f"{'λ逐位':>6} {'max|Δλ|':>9} | {'orth occ 原':>11} {'orth 修2':>10} | "
           f"{'vOps 原':>8} {'vOps 修2':>9} {'Δ%':>7} | {'判定 原':>8} {'判定 修2':>8}")
    print(hdr); print("-" * len(hdr))
    for (fam, n, seeds) in CASES:
        for s in range(seeds):
            A, info = K.fam(fam, n, 5000 + s)
            out = {}
            for tag, e in (("o", eo), ("2", e2)):
                _, W, V, err = K.run(e, A, 0, stats=True)
                out[tag] = dict(W=W, V=V, st=K.parse_stats(err)["vec_ops"], err=err)
            _, _, _, errd = K.run(d2, A, 0, stats=True)
            lk2 = lamok(errd)
            _, _, _, erro = K.run(eo, A, 0, stats=True)
            # 原版 lamOk：用 var_dbg（= fix1 的插桩版）看不出来，直接靠「λ 位是否变」+ 手工推理；
            # 这里用 orig 的 λ 与 scipy 比来判本次是否已回退到 QL 也无从区分，故只报修2 的 lamOk。
            same, dl = K.bits_equal(out["o"]["W"], out["2"]["W"])
            ro = K.judge(A, 0, out["o"]["W"][0], out["o"]["V"][0])
            r2 = K.judge(A, 0, out["2"]["W"][0], out["2"]["V"][0])
            vo, v2 = out["o"]["st"], out["2"]["st"]
            ok_o = "PASS" if all(ro[k] / K.TOL <= 1 for k in ("lam", "orth", "recon")) and ro["fin"] else "FAIL"
            ok_2 = "PASS" if all(r2[k] / K.TOL <= 1 for k in ("lam", "orth", "recon")) and r2["fin"] else "FAIL"
            print(f"{fam:>8} {n:>4} {s:>4} | {'?':>8} {lk2:>9} | "
                  f"{'YES' if same else 'NO':>6} {dl:>9.3g} | {ro['orth']/K.TOL:>11.3g} "
                  f"{r2['orth']/K.TOL:>10.3g} | {vo:>8} {v2:>9} {100.0*(v2-vo)/vo:>+6.2f}% | "
                  f"{ok_o:>8} {ok_2:>8}   {info}")


if __name__ == "__main__":
    main()
