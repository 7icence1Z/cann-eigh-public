# -*- coding: utf-8 -*-
"""扫描各变体在多个 n 上的 UB 越界情况（依赖 hostsim shim 的 [UB-OOB] abort）。"""
import sys, os, tempfile
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path

VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
variants = ["w77-safe-v2", "w80-fast", "w81-fastfix"]
ns = [51, 64, 100, 200, 256]

for v in variants:
    for n in ns:
        A = np.ascontiguousarray(judge.make_A(n, 'random', 0, 0), dtype=np.float32)
        mf = Path(tempfile.gettempdir()) / f"m{n}.bin"
        A.tofile(mf)
        os.environ["EIGH_MATRIX_FILE"] = str(mf)
        ok, msg = R.build_and_run(VD / v, n, 1, 0, 9, 0,
                                  Path(tempfile.gettempdir()) / f"o{n}.bin", blocks=1)
        oob = [l.strip() for l in msg.split("\n") if "UB-OOB" in l]
        if ok:
            note = "OK"
        elif oob:
            note = oob[0]
        else:
            note = msg.strip().split("\n")[-1][:60]
        print(f"  {v:<14} n={n:<4} {'OK ' if ok else 'FAIL'} {note}", flush=True)
