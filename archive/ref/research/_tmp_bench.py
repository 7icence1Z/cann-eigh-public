import os, time, numpy as np, scipy.linalg as sla
rng = np.random.default_rng(0)
n = 256
X = rng.standard_normal((n, n)).astype(np.float32)
A32 = (X @ X.T).astype(np.float32)
A64 = A32.astype(np.float64)
def bench(f, A, reps):
    f(A.copy()); ts=[]
    for _ in range(reps):
        t0=time.perf_counter(); f(A.copy()); ts.append((time.perf_counter()-t0)*1e6)
    ts.sort(); return ts[len(ts)//2], ts[0]
import scipy
print("scipy", scipy.__version__, "threads_env OPENBLAS=", os.environ.get("OPENBLAS_NUM_THREADS","unset"))
for label, f, A, reps in [
    ("eigh fp64 driver=evd", lambda M: sla.eigh(M, driver="evd"), A64, 15),
    ("eigh fp64 driver=evr", lambda M: sla.eigh(M, driver="evr"), A64, 15),
    ("eigh fp32 driver=evd", lambda M: sla.eigh(M.astype(np.float64), driver="evd"), A32, 15),
]:
    med, mn = bench(f, A, reps)
    print(f"{label:26s} median={med:9.1f} us  min={mn:9.1f} us")