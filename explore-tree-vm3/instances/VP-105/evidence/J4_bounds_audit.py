#!/usr/bin/env python3
# VP-105 J4: static upper-bound audit for UB buffers in W13-V150-divguard kernel.
# Encodes allocations from work/W13-V150-divguard/code/op_kernel/linalg_lstsq.cpp
# (Process(): lines 62-75) and the max element index used per buffer.
import sys

def align8(x):
    return (x + 7) & ~7

def audit(m, n, k, label):
    mp = align8(m)
    R = 8
    rowForA = align8(R * n)
    rowForB = align8(R) * k
    rowAlloc = max(rowForA, rowForB)
    tForA = align8(R) * n
    tForB = align8(R) * k
    tAlloc = max(tForA, tForB)
    # capacities in floats (InitBuffer adds +32 bytes == +8 floats of slack)
    cap = {
        'ubRow': rowAlloc,
        'ubT':   tAlloc,
        'ubCol': mp,
        'ubC':   mp,
        'ubV':   mp,
        'ubX':   mp,
        'ubSol': ((n * k + 7) // 8) * 8,   # (n*k+7)/8*32B = round_up8(n*k) floats
    }
    # max index actually touched (0-based), derived from loops:
    need = {
        'ubRow': max((R - 1) * n + (n - 1), (R - 1) * k + (k - 1)) + 1,   # r*mN+c / r*mK+c, r<=Re-1<=R-1
        'ubT':   max((n - 1) * R + (R - 1), (k - 1) * R + (R - 1)) + 1,     # c*Rt+r, c<=n-1/k-1, r<=R-1
        'ubCol': m,                                                          # colBytes=mp floats copied; GetValue(i), i<=m-1
        'ubC':   m,                                                          # same copy; accumulator i in [n,m-1]
        'ubV':   m,                                                          # SetValue(j) & SetValue(i), i<=m-1
        'ubX':   n,                                                          # DataCopyPad colBytes=mp floats; index jj<=n-1
        'ubSol': n * k,                                                      # i*mK+c, i<=n-1, c<=k-1
    }
    ok = True
    print(f"== {label}: m={m} n={n} k={k} -> mp={mp} ==")
    for name in ('ubRow', 'ubT', 'ubCol', 'ubC', 'ubV', 'ubX', 'ubSol'):
        c, u = cap[name], need[name]
        good = u <= c
        ok &= good
        print(f"  {name:6s} capacity={c:5d} max_index+1={u:5d}  {'OK' if good else 'OVERFLOW'}")
    # changed hunk (lines 270-276) indices only: ubCol.GetValue(jj), ubX.GetValue/SetValue(jj), ubCol.GetValue(i)
    jj_max = n - 1
    print(f"  [hunk] jj_max={jj_max}  ubCol.cap={cap['ubCol']}  ubX.cap={cap['ubX']}  "
          f"{'OK' if jj_max < min(cap['ubCol'], cap['ubX']) else 'OVERFLOW'}")
    ok &= jj_max < min(cap['ubCol'], cap['ubX'])
    return ok

allok = True
for (m, n, k, lab) in [(32, 16, 4, 'J3 shape'), (37, 13, 7, 'stress unaligned + k>n+1'),
                       (33, 32, 12, 'stress n~m, k<n+1'), (64, 8, 8, 'stress k==n')]:
    allok &= audit(m, n, k, lab)
print('AUDIT:', 'PASS' if allok else 'FAIL')
sys.exit(0 if allok else 1)
