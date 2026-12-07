import sys, numpy as np
import hs571y as H

# 复现已知失效格：n=16, 2簇 gap=1e-7, k2lib 的 clu2 生成器 + 同样种子
e0 = H.build('var_orig', 1)
e1 = H.build('var_B', 0)

for (n, gap, seed) in ((16, 1e-7, 5004), (15, 1e-7, 5004), (16, 1e-6, 5004)):
    A = H.fam('clu2', n, seed, gap=gap)
    d = np.linalg.eigvalsh(np.asarray(A, np.float64).astype(np.float64))
    print("n=%d gap=%.0e sorted-adjacent-min-gap=%.3e" % (n, gap, np.min(np.diff(d))))
    for nm, e in (('orig', e0), ('B', e1)):
        Ao, W, V, err = H.run(e, A, uplo=0, warm=0, reps=0, stats=True)
        j = H.judge(A, 0, W, V)
        oc = H.occ(j)
        print("   %-4s lam=%.3e orth=%.6f recon=%.3e | occ lam=%.3g orth=%.6g recon=%.3g | kmax=%s"
              % (nm, j['lam'], j['orth'], j['recon'], oc['lam'], oc['orth'], oc['recon'], H.kmax_of(W)))
