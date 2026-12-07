import time, numpy as np
import hs571y as H

e0 = H.build('var_orig', 1)
e1 = H.build('var_B', 0)
print("exes differ:", e0 != e1)

for n, bt in ((15, 1), (64, 1), (200, 2), (256, 4)):
    A = H.fam('random', n, 7)
    A = np.repeat(A[None], bt, axis=0)
    for nm, e in (('orig', e0), ('B', e1)):
        for stats in (True, False):
            t = time.perf_counter()
            Ao, W, V, err = H.run(e, A, uplo=0, warm=3, reps=5, stats=stats)
            el = time.perf_counter() - t
            print("n=%-4d bt=%d %-4s stats=%d  median_us=%9.1f  wall=%.1fs  vec=%d"
                  % (n, bt, nm, stats, H.median_us(err), el, H.vec_ops(err)))
