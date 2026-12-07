import sys, os, time, tempfile, hashlib
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path
VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
TD = Path(tempfile.gettempdir())

def run(v, n, b, tag):
    A = np.ascontiguousarray(judge.make_A(n, "random", 0, 0), dtype=np.float32)
    mats = np.repeat(A[None, :, :], b, axis=0).astype(np.float32)
    mf = TD / ("bi_%s.bin" % tag); mats.tofile(mf)
    os.environ["EIGH_MATRIX_FILE"] = str(mf)
    of = TD / ("bo_%s.bin" % tag)
    t0 = time.time()
    ok, msg = R.build_and_run(VD / v, n, b, 0, 9, 0, of, blocks=min(b, 40))
    dt = (time.time() - t0) * 1000
    return ok, dt, of

print("=== n<=200 逐位一致性（w86 vs w94）===")
for n, b in [(200, 2), (128, 4), (100, 8)]:
    ok1, _, f1 = run("w86-g256", n, b, "a")
    ok2, _, f2 = run("w94-leaf32", n, b, "b")
    h1 = hashlib.md5(f1.read_bytes()).hexdigest()
    h2 = hashlib.md5(f2.read_bytes()).hexdigest()
    print("  n=%-4d b=%d  %s   md5 %s vs %s" % (n, b, "逐位相同" if h1 == h2 else "不同(!)", h1[:8], h2[:8]), flush=True)

print("=== n=256 耗时 ===")
for n, b in [(256, 1), (256, 4)]:
    run("w94-leaf32", n, b, "warm")
    ok, dt, _ = run("w94-leaf32", n, b, "c")
    print("  w94-leaf32 n=%d b=%d  %7.1f ms  %s" % (n, b, dt, "OK" if ok else "FAIL"), flush=True)
