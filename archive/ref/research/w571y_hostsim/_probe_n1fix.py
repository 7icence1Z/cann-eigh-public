import numpy as np
import hs571y as H

A = H.fam("random", 1, 70001)
e1 = H.build(H.HERE / "var_B1", 0)
print("B1 md5", H.md5f(H.HERE / "var_B1" / "linalg_eigh.cpp"))
for k in range(2):
    _, W, V, err = H.run(e1, A, uplo=0, stats=False)
    print("B1 第%d次 n=1: W=%r V=%r" % (k + 1, list(map(float, np.ravel(W))), list(map(float, np.ravel(V)))))
print("真值:", np.linalg.eigvalsh(H.a_eff(A, 0)))
# 回归：B1 在 n=15/16 双簇失效格上应与 B 完全一致
for n, gap in ((16, 1e-7), (15, 1e-6)):
    M = H.fam("clu2", n, 5004, gap=gap)
    eB = H.build(H.HERE / "var_B", 0)
    _, W0, V0, _ = H.run(eB, M, uplo=0, stats=False)
    _, W1, V1, _ = H.run(e1, M, uplo=0, stats=False)
    print("n=%d gap=%.0e  B vs B1 位同: W=%s V=%s" % (n, gap, H.bits_equal(W0, W1)[0], H.bits_equal(V0, V1)[0]))
