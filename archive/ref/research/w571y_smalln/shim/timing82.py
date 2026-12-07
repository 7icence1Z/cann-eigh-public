# -*- coding: utf-8 -*-
"""耗时对比：w77 / w80-fast / w82-nof32（本地秒，judge ≈ ×8.1）"""
import sys, os, time, tempfile
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path

VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
shapes = [(64, 1), (200, 2), (256, 1)]
for v in ["w77-safe-v2", "w80-fast", "w82-nof32"]:
    parts = []
    for n, b in shapes:
        A = np.ascontiguousarray(judge.make_A(n, "random", 0, 0), dtype=np.float32)
        mats = np.repeat(A[None, :, :], b, axis=0).astype(np.float32)
        mf = Path(tempfile.gettempdir()) / f"t{n}_c.bin"
        mats.tofile(mf)
        os.environ["EIGH_MATRIX_FILE"] = str(mf)
        t0 = time.time()
        ok, msg = R.build_and_run(VD / v, n, b, 0, 9, 0,
                                  Path(tempfile.gettempdir()) / f"to{n}_c.bin", blocks=min(b, 40))
        dt = time.time() - t0
        parts.append(f"n{n}b{b}={dt*1000:7.1f}ms{'' if ok else '(!)'}")
    print(f"  {v:<14} " + "  ".join(parts), flush=True)
