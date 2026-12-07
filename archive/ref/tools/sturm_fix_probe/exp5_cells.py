#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""exp5_cells.py -- EXPERIMENT 5 (+ a bit-exactness cross-check of probe2_variants).

Question: does the sign-conversion fix move the cells that already pass?

Pipeline: everything is reused from ref/tools/sturm_acc/sturm_lib.py
(prepare / thomas_solve / rayleigh / gram_schmidt / metrics / occ1).  The only
thing that changes is the Sturm count that feeds the bisection, so any
difference in lambda/V/occupancy is caused by the conversion alone:

  scheme 'legacy'  : S += clamp(1e30*PM, -1, 1)      (kernel :4407-4420, no floor)
  scheme 'fixed'   : S += (PM >= 0 ? +1 : -1)        (exact sign -> +-1, no floor)
  scheme 'floor30' : S += clamp(1e30*PM, -1, 1) after PM += 1e-30

Counting is done on the kernel's own pivot convention
      PM[i] = x - d[i] - e[i-1]^2/PM[i-1],      N = #(PM >= 0)
i.e. the kernel's lane, not the textbook one, because the two differ at a zero
pivot (the sign of the resulting pole flips).

Usage: py -3 exp5_cells.py
"""
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'sturm_acc'))
import sturm_lib as L                                        # noqa: E402

F32 = np.float32
F64 = np.float64
BIAS = F32(1.0e-20)


# ---------------------------------------------------------------- helpers
def read_problem(path):
    with open(path, 'r', encoding='ascii') as f:
        txt = f.read().split('\n')
    d = {'xgrid': np.zeros(0, F32)}
    for line in txt:
        p = line.split()
        if not p:
            continue
        if p[0] == 'name':
            d['name'] = p[1]
        elif p[0] == 'n':
            d['n'] = int(p[1])
        elif p[0] == 'd':
            d['d'] = np.array([struct.unpack('<f', struct.pack('<I', int(v, 16)))[0]
                               for v in p[1:]], F32)
        elif p[0] == 'e':
            d['e'] = np.array([struct.unpack('<f', struct.pack('<I', int(v, 16)))[0]
                               for v in p[1:]], F32)
        elif p[0] == 'wref':
            d['wref'] = np.array([struct.unpack('<d', struct.pack('<Q', int(v, 16)))[0]
                                  for v in p[1:]], F64)
        elif p[0] == 'xgrid':
            d['xgrid'] = np.array([struct.unpack('<f', struct.pack('<I', int(v, 16)))[0]
                                   for v in p[2:]], F32)
    return d


def pm_scan(d, e2, sig, scheme='legacy', pivmin=None):
    """Kernel-faithful vectorised PM chain for m shifts.  -> N (int array, m)"""
    n = d.size
    sig = np.asarray(sig, F32)
    cs = -(d + BIAS)                                      # :4358 :4398
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        PM = (sig[None, :] + cs[:, None]).astype(F32)      # :4450
        if scheme == 'floor30':
            PM = (PM + F32(1e-30)).astype(F32)
        for i in range(1, n):
            PM[i] = (PM[i] - (e2[i - 1] / PM[i - 1]).astype(F32)).astype(F32)
            if scheme == 'floor30':
                PM[i] = (PM[i] + F32(1e-30)).astype(F32)
    if scheme in ('legacy', 'floor30'):
        t = (PM * F32(1e30)).astype(F32)
        t = np.clip(t, F32(-1.0), F32(1.0)).astype(F32)     # Maxs/Mins
        S = t.sum(axis=0, dtype=F32)
        N = ((S + F32(n)) * F32(0.5) + F32(0.5)).astype(np.int32)
    elif scheme == 'fixed':
        S = np.where(PM >= 0, F32(1.0), F32(-1.0)).sum(axis=0, dtype=F32)
        N = ((S + F32(n)) * F32(0.5) + F32(0.5)).astype(np.int32)
    elif scheme == 'nlt':
        N = (n - (PM < 0).sum(axis=0)).astype(np.int32)
    elif scheme == 'signbit':
        N = (n - np.signbit(PM).sum(axis=0)).astype(np.int32)
    else:
        raise ValueError(scheme)
    return N


def bisect_pm(d, e, scheme, R=16, glo=None, ghi=None):
    n = d.size
    e2 = (e * e).astype(F32)
    if glo is None:
        glo, ghi = L.gershgorin(d, e)
    lo = np.full(n, F32(glo), F32)
    hi = np.full(n, F32(ghi), F32)
    tgt = np.arange(n, dtype=np.int32)
    for _ in range(int(R)):
        mid = ((lo + hi) * F32(0.5)).astype(F32)
        N = pm_scan(d, e2, mid, scheme)
        m = N <= tgt
        lo = np.where(m, mid, lo).astype(F32)
        hi = np.where(m, hi, mid).astype(F32)
    lam = ((lo + hi) * F32(0.5)).astype(F32)
    return lam, lo, hi


# ---------------------------------------------------------------- cross-check
def xcheck(problem_paths):
    """Compare pm_scan against the C++ dump for every dumped (method, floor)."""
    combos = {(0, 0): 'nlt', (1, 0): 'signbit', (2, 0): 'legacy', (3, 0): 'fixed',
              (2, 1): 'floor30', (3, 1): 'floor30', (0, 3): None, (0, 6): None}
    tot = 0
    bad = 0
    for path in problem_paths:
        pr = read_problem(path)
        dname = os.path.join(HERE, 'dumps_%s.txt' % pr['name'])
        if not os.path.exists(dname):
            print('# no dump for %s (skipped)' % pr['name'])
            continue
        e2 = (pr['e'] * pr['e']).astype(F32)
        got = {}
        with open(dname, 'r', encoding='utf-16') as f:
            for line in f:
                p = line.split()
                if not p or p[0] != 'D':
                    continue
                key = (int(p[1]), int(p[2]))
                got.setdefault(key, []).append((p[3], int(p[4])))
        for key, rows in got.items():
            sch = combos.get(key)
            if sch is None:
                continue
            xs = np.array([struct.unpack('<f', struct.pack('<I', int(b, 16)))[0] for b, _ in rows], F32)
            want = np.array([v for _, v in rows], np.int32)
            have = pm_scan(pr['d'], e2, xs, sch)
            nbad = int((have != want).sum())
            tot += want.size
            bad += nbad
            if nbad:
                i = int(np.argmax(have != want))
                print('  MISMATCH %-10s combo=%s at x=%r: c++ %d numpy %d' %
                      (pr['name'], key, float(xs[i]), want[i], have[i]))
    print('XCHECK pm_scan vs probe2_variants --dump: %d probes compared, %d mismatches'
          % (tot, bad))
    return bad


# ---------------------------------------------------------------- exp 5
def build_problem(family, n, seed=0, gap=None):
    """prepare() for the judged families + a structured builder for the triggers."""
    if family in ('toeplitz', 'pathlap'):
        A32 = np.zeros((n, n), F32)
        idx = np.arange(n)
        A32[idx, idx] = F32(2.0)
        if family == 'pathlap':
            A32[0, 0] = A32[n - 1, n - 1] = F32(1.0)
        s = F32(1.0) if family == 'toeplitz' else F32(-1.0)
        A32[idx[:-1], idx[1:]] = s
        A32[idx[1:], idx[:-1]] = s
        A32 = np.ascontiguousarray(A32)
        A = A32.astype(F64)
        w_ref, V_ref = np.linalg.eigh(A)
        d32, e32, Q32 = L.householder_tridiag(A32, F32)
        d64, e64, Q64 = L.householder_tridiag(A32, F64)
        return dict(family=family, n=n, seed=seed, A32=A32, A=A, w_ref=w_ref,
                    V_ref=V_ref, d32=d32, e32=e32, Q32=Q32, d64=d64, e64=e64, Q64=Q64)
    return L.prepare(family, n, seed, gap=gap)


def run_cell(name, family, n, seed=0, R=16, gap=None):
    prob = build_problem(family, n, seed, gap)
    out = {}
    for scheme in ('legacy', 'fixed', 'floor30'):
        d = prob['d32'].astype(F32)
        e = prob['e32'].astype(F32)
        lam_bs, lo, hi = bisect_pm(d, e, scheme, R=R)
        # same inverse-iteration / ortho / back-transform pipeline as sturm_lib.solve
        saved = L.sturm_bisect

        def _bis(dd, ee, Rr, glo=None, ghi=None, bias=None, _s=scheme):
            return bisect_pm(dd, ee, _s, R=int(Rr))
        L.sturm_bisect = _bis
        try:
            lam, V, info = L.solve(prob, R=R, lam_mode='bisect', iters=2, ortho='gs2')
        finally:
            L.sturm_bisect = saved
        o1, o2, o3, rel = L.metrics(prob, lam, V)
        Vl = np.asarray(V, F64)
        nrm2 = float(np.linalg.norm(Vl.T @ Vl - np.eye(prob['n']), 'fro'))
        An = float(np.linalg.norm(prob['A'], 'fro'))
        nrm3 = float(np.linalg.norm(prob['A'] - (Vl * lam.astype(F64)) @ Vl.T, 'fro')) / An
        out[scheme] = dict(lam=lam.astype(F64), V=V, o1=o1, o2=o2, o3=o3,
                           nrm2=nrm2, nrm3=nrm3,
                           lamerr=float(np.max(np.abs(lam.astype(F64) - prob['w_ref']))),
                           bisect=float(np.max(np.abs(lam_bs.astype(F64) - prob['w_ref']))),
                           bs_lam=lam_bs.astype(F64))
    # compare
    dl = np.abs(out['fixed']['bs_lam'] - out['legacy']['bs_lam'])
    nch = int((dl > 0).sum())
    print('%-14s n=%-4d | bisect-err  legacy %-9.3e fixed %-9.3e floor30 %-9.3e'
          % (name, n, out['legacy']['bisect'], out['fixed']['bisect'], out['floor30']['bisect']))
    print('%-14s        | occ1 (crit1)  legacy %-9.3e fixed %-9.3e floor30 %-9.3e  pass(<1) %s %s %s'
          % ('', out['legacy']['o1'], out['fixed']['o1'], out['floor30']['o1'],
             'Y' if out['legacy']['o1'] < 1 else 'N',
             'Y' if out['fixed']['o1'] < 1 else 'N',
             'Y' if out['floor30']['o1'] < 1 else 'N'))
    print('%-14s        | occ2(VtV-I)  legacy %-9.3e fixed %-9.3e floor30 %-9.3e   occ3(res)  %-9.3e %-9.3e %-9.3e'
          % ('', out['legacy']['o2'], out['fixed']['o2'], out['floor30']['o2'],
             out['legacy']['o3'], out['fixed']['o3'], out['floor30']['o3']))
    print('%-14s        | raw |VtV-I|_F legacy %-9.3e fixed %-9.3e  raw |A-VLVt|/|A| %-9.3e %-9.3e  max|lam-wref| %-9.3e %-9.3e'
          % ('', out['legacy']['nrm2'], out['fixed']['nrm2'],
             out['legacy']['nrm3'], out['fixed']['nrm3'],
             out['legacy']['lamerr'], out['fixed']['lamerr']))
    print('%-14s        | lambda lanes changed by the fix: %d/%d  max|dlam|=%.3e'
          % ('', nch, n, float(dl.max()) if nch else 0.0))
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'xcheck':
        pdir = os.path.join(HERE, 'problems')
        paths = [os.path.join(pdir, f) for f in ('toeplitz64.txt', 'pathlap64.txt',
                                                 'toeplitz50.txt', 'pathlap50.txt')]
        xcheck(paths)
        sys.exit(0)
    print('# EXPERIMENT 5 -- does the fix move the cells that already pass?')
    print('# cell = (family, n).  legacy = kernel today (fold, no floor);',
          'fixed = exact +-1, no floor; floor30 = fold + 1e-30 pivot floor.')
    cells = [('toeplitz', 50, 0), ('toeplitz', 64, 0),
             ('pathlap', 50, 0), ('pathlap', 64, 0),
             ('random', 50, 0), ('random', 64, 0),
             ('cluster', 50, 0), ('cluster', 64, 0),
             ('tight', 50, 0), ('tight', 64, 0),
             ('laplacian', 50, 0), ('laplacian', 64, 0),
             ('scaled', 50, 0), ('scaled', 64, 0),
             ('pair', 50, 0), ('pair', 64, 0)]
    for fam, n, seed in cells:
        run_cell('%s%d' % (fam, n), fam, n, seed, gap=1e-4 if fam == 'pair' else None)
    print('# n >= 65 cells: the Sturm path is gated off (kSturmMinN=49, n<=64 only)')
    for fam, n, seed in [('random', 200, 0), ('random', 256, 0), ('scaled', 256, 0)]:
        run_cell('%s%d' % (fam, n), fam, n, seed)
