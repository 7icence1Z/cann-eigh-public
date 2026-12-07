import sys, os, time, tempfile
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path
VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
A = np.ascontiguousarray(judge.make_A(256, "random", 0, 0), dtype=np.float32)
mf = Path(tempfile.gettempdir()) / "tz.bin"; A.tofile(mf)
os.environ["EIGH_MATRIX_FILE"] = str(mf)
R.build_and_run(VD / "w91-uvf32", 256, 1, 0, 9, 0, Path(tempfile.gettempdir()) / "oz.bin", blocks=1)
t0 = time.time()
ok, msg = R.build_and_run(VD / "w91-uvf32", 256, 1, 0, 9, 0, Path(tempfile.gettempdir()) / "oz.bin", blocks=1)
print("  w91 n=256 b=1  %7.1f ms  %s" % ((time.time()-t0)*1000, "OK" if ok else "FAIL"))
