#!/usr/bin/env python3
"""n=15 / n=16：pkgB1 与 pkgNoSturm 的执行路径是否恒等（语义级对照）。"""
import numpy as np
import hs571y as HS
from abl import VARS, run_one, uni, cluster_gap

for n in (15, 16):
    for fam in ("random", "cluster"):
        A = HS.fam(fam, n, 12345) if fam == "random" else cluster_gap(n, 12345)
        _, Wb, Vb, eb = run_one("base", A, stats=True)
        _, Wn, Vn, en = run_one("nosturm", A, stats=True)
        sv, mv = HS.bits_equal(Vn, Vb)
        sw, mw = HS.bits_equal(Wn, Wb)
        eb_ = uni(eb); en_ = uni(en)
        print("n=%-3d %-8s V same=%-5s max=%.3e | W same=%-5s max=%.3e | est %s vs %s"
              % (n, fam, sv, mv, sw, mw, eb_.get("est"), en_.get("est")))
