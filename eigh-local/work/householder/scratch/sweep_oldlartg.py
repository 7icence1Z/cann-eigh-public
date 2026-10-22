import sys
import numpy as np
import chain_fix as C
def dlartg_old(f, g, R):
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, 1.0, g
    r = R(np.sqrt(R(R(f * f) + R(g * g))))
    cs = R(f / r); sn = R(g / r)
    if abs(f) > abs(g) and cs < 0:
        cs, sn, r = -cs, -sn, -r
    return cs, sn, r
C.dlartg = dlartg_old
import subprocess
sys.argv = ['x', sys.argv[1], sys.argv[2]]
exec(open('sweep.py').read().replace('from chain_fix import mk_R, solve_full, tridiag, dsteqr', 'from chain_fix import mk_R, solve_full, tridiag, dsteqr\nimport chain_fix'))
