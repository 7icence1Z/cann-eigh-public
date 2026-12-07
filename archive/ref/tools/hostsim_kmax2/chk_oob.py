import sys, os, tempfile
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path
VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
for v, n in [("w87-g256base", 200), ("w87-g256base", 256), ("w84-dlaed6", 256), ("w84-dlaed6", 200)]:
    A = np.ascontiguousarray(judge.make_A(n, "random", 0, 0), dtype=np.float32)
    mf = Path(tempfile.gettempdir()) / "tq.bin"; A.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    ok, msg = R.build_and_run(VD / v, n, 1, 0, 9, 0, Path(tempfile.gettempdir()) / "oq.bin", blocks=1)
    oob = [l.strip() for l in msg.split("\n") if "UB-OOB" in l]
    print("  %-14s n=%d  %s  %s" % (v, n, "OK" if ok else "FAIL", oob[0] if oob else ""), flush=True)
