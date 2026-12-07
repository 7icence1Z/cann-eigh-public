import numpy as np
import hs571y as H

A = H.fam("random", 1, 70001)
print("A =", A.ravel(), " eig =", np.linalg.eigvalsh(H.a_eff(A, 0)))
e0 = H.build(H.HERE / "var_orig", 1)
e1 = H.build(H.HERE / "var_B", 0)
for tag, e in (("orig", e0), ("B", e1)):
    for k in range(2):
        _, W, V, err = H.run(e, A, uplo=0, stats=False)
        print("%-4s 第%d次: W=%r V=%r" % (tag, k + 1, list(map(float, np.ravel(W))), list(map(float, np.ravel(V)))))

# 再看 n=1 紧接着一次 n=8 之后（模拟 UB 里留了上一批数据的情形）
M = H.fam("scaled", 8, 3)
_, W8, V8, _ = H.run(e1, M, uplo=0, stats=False)
print("先跑一次 n=8：W[0]=%r" % float(np.ravel(W8)[0]))
_, W, V, _ = H.run(e1, A, uplo=0, stats=False)
print("再跑 n=1  B : W=%r" % list(map(float, np.ravel(W))))
_, W, V, _ = H.run(e0, M, uplo=0, stats=False)
_, W, V, _ = H.run(e0, A, uplo=0, stats=False)
print("再跑 n=1 orig: W=%r" % list(map(float, np.ravel(W))))
