#!/usr/bin/env python3
"""基准：三变体编译 + 关键 n 的耗时/结果，确定全扫可行性与每格成本。"""
import json
import sys
import time
from pathlib import Path

import numpy as np

import sb

T0 = time.time()
exes = {}
for tag, d, host in (("orig", "var_orig", "mt"), ("FIXM", "var_FIXM", "mt"), ("FIXMA", "var_FIXMA", "mt")):
    t = time.time()
    exes[tag] = str(sb.build(sb.HERE / d, host=host, aline=1))
    print("build %-5s %-5s %6.1fs %s" % (tag, host, time.time() - t, exes[tag]), flush=True)
exes["orig_st"] = str(sb.build(sb.HERE / "var_orig", host="st", aline=1))

NS = [1, 2, 8, 16, 24, 25, 40, 56, 64, 65, 72, 100, 128, 200, 256, 257]
print("%-4s %-6s %-3s %-6s %-8s | %-9s %-9s %-9s %-6s" %
      ("n", "blocks", "u", "sec", "ub", "lam_occ", "orth_occ", "recon_occ", "verdict"))
for n in NS:
    A = sb.fam("random", n, 70000 + n)
    b = sb.blockdim(n)
    for u in (0, 1):
        t = time.time()
        W, V, err = sb.run(exes["orig"], A, uplo=u, blocks=b, tag="b")
        dt = time.time() - t
        if W is None:
            print("%-4d %-6d %-3d %-6.2f %-8s | %s" % (n, b, u, dt, "-", err[:90]), flush=True)
            continue
        j = sb.judge(A, u, W, V)
        o = sb.occ(j)
        print("%-4d %-6d %-3d %-6.2f %-8d | %-9.3g %-9.3g %-9.3g %-6s" %
              (n, b, u, dt, sb.ubtotal(err), o["lam"], o["orth"], o["recon"],
               "FAIL" if sb.fail(j) else "pass"), flush=True)
print("total %.1fs" % (time.time() - T0))
