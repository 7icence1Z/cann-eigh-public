import numpy as np
import scipy
from scipy.linalg import lapack as L

print("scipy", scipy.__version__, "numpy", np.__version__)
rng = np.random.default_rng(0)
m, n, k = 12, 5, 3
A = rng.standard_normal((m, n)).astype(np.float32)
B = rng.standard_normal((m, k)).astype(np.float32)
print("A.dtype", A.dtype)
res = L.sgels(A, B, trans='N')
print("sgels returns", len(res))
for i, r in enumerate(res):
    if hasattr(r, "dtype"):
        print(" ", i, "dtype", r.dtype, "shape", r.shape)
    else:
        print(" ", i, r)
x = res[1]
print("x dtype == float32:", x.dtype == np.float32)
print("x[:n,:k]=\n", x[:n, :k])
A64, B64 = A.astype(np.float64), B.astype(np.float64)
x64 = L.sgels(A64, B64, trans='N')[1]
print("x64 dtype", x64.dtype)
print("|x32 - x64| max:", np.max(np.abs(x[:n, :k].astype(np.float64) - x64[:n, :k])))
print("|x32 - x64| max (float32 rounded):", np.max(np.abs(x[:n, :k].astype(np.float64) - x64[:n, :k].astype(np.float32).astype(np.float64))))
