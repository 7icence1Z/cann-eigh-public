import sys, os, time, tempfile
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path
VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
for v in ["w80-fast", "w83-f32rank"]:
    parts = []
    for n, b in [(200, 2), (256, 1)]:
        A = np.ascontiguousarray(judge.make_A(n, "random", 0, 0), dtype=np.float32)
        mats = np.repeat(A[None, :, :], b, axis=0).astype(np.float32)
        mf = Path(tempfile.gettempdir()) / ("t%d_e.bin" % n)
        mats.tofile(mf)
        os.environ["EIGH_MATRIX_FILE"] = str(mf)
        t0 = time.time()
        ok, msg = R.build_and_run(VD / v, n, b, 0, 9, 0,
                                  Path(tempfile.gettempdir()) / ("to%d_e.bin" % n), blocks=min(b, 40))
        parts.append("n%db%d=%7.1fms%s" % (n, b, (time.time()-t0)*1000, "" if ok else "(!)"))
    print("  %-14s %s" % (v, "  ".join(parts)), flush=True)
