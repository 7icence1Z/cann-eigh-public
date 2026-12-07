#!/usr/bin/env python3
"""Step 5b：补丁的**代价分布**（不是单一格子），用插桩副本 var_dbg 取地面真相。

var_dbg = var_fix + 两行 fprintf（打印 kmax 与 M1DALineInvitOrth 的返回值）。
插桩不影响任何数值（vecOps / λ / V 与 var_fix 逐位相同，见 step5b 的断言）。

三类：
  0  未触碰      ΔvOps == 0                （kmax<=1，或 n>64 根本不进这段）
  1  仅 MGS      Orth 返回 true            ⇒ 多发 (6n+3) x 簇数 条向量语句
  2  回退慢路    Orth 返回 false           ⇒ 多发 MGS + 整段 QL-Z 重跑（那一格接近翻倍）
用法： py -3 step5b_cost.py [seeds] [n 列表]
"""
import sys
from pathlib import Path
import numpy as np
import k2lib as K

HERE = Path(__file__).resolve().parent


def orth_ret(err):
    for l in err.splitlines():
        if "Orth returned" in l:
            return int(l.split("Orth returned")[1].split()[0])
        if "Orth skipped" in l:
            return -1
    return None


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    ns = [int(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "15,16,50,64").split(",")]
    eo = K.build(HERE / "var_orig")
    ef = K.build(HERE / "var_fix")
    ed = K.build(HERE / "var_dbg")
    gaps = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    hdr = (f"{'族':>6} {'n':>4} | {'格':>4} {'未触碰':>6} {'仅MGS':>6} {'回退':>4} | "
           f"{'ΔvOps(MGS)':>10} {'Δ%(MGS)':>9} | {'ΔvOps(回退)':>12} {'Δ%(回退)':>10} | {'插桩一致性':>12}")
    print(hdr); print("-" * len(hdr))
    for fam in ("clu2", "rand2"):
        for n in ns:
            c = [0, 0, 0]
            dm = pm = df = pf = 0.0
            ok_instr = True
            for s in range(seeds):
                g = gaps[s % len(gaps)] if fam == "clu2" else None
                A, _ = K.fam(fam, n, 5000 + s, gap=g)
                _, Wo, Vo, ero = K.run(eo, A, 0, stats=True)
                _, Wf, Vf, erf = K.run(ef, A, 0, stats=True)
                _, Wd, Vd, erd = K.run(ed, A, 0, stats=True)
                vo = K.parse_stats(ero)["vec_ops"]
                vf = K.parse_stats(erf)["vec_ops"]
                vd = K.parse_stats(erd)["vec_ops"]
                same, _ = K.bits_equal(Wf, Wd)
                samv, _ = K.bits_equal(Vf, Vd)
                if vf != vd or not same or not samv:
                    ok_instr = False
                r = orth_ret(erd)
                d = vd - vo
                if d == 0:
                    c[0] += 1
                elif r == 1:
                    c[1] += 1; dm = max(dm, d); pm = max(pm, 100.0 * d / vo)
                else:
                    c[2] += 1; df = max(df, d); pf = max(pf, 100.0 * d / vo)
            print(f"{fam:>6} {n:>4} | {seeds:>4} {c[0]:>6} {c[1]:>6} {c[2]:>4} | "
                  f"{dm:>10.0f} {pm:>+8.2f}% | {df:>12.0f} {pf:>+9.2f}% | "
                  f"{'OK' if ok_instr else '不一致!':>12}")
    print(f"\n（每簇的 MGS 代价 = 6n+3 条：n=15/16/50/64 → 93/99/303/387）")


if __name__ == "__main__":
    main()
