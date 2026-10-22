import sys
import numpy as np
import chain_fix as C

def dlapy2(x, y, R):
    w = max(abs(x), abs(y)); z = min(abs(x), abs(y))
    if z == 0.0:
        return w
    return R(w * np.sqrt(R(1.0 + R((z / w) ** 2))))

def dlartg_exact(f, g, R):
    if g == 0.0:
        return 1.0, 0.0, f
    if f == 0.0:
        return 0.0, float(np.sign(g)), abs(g)
    f1 = abs(f)
    d = R(np.sqrt(R(R(f * f) + R(g * g))))
    c = R(f1 / d)
    r = float(np.copysign(d, f))
    s = R(g / r)
    return c, s, r

def make_run(variant):
    if 'lartg' in variant:
        C.dlartg = dlartg_exact
    return C
if __name__ == '__main__':
    import sweep_entry
