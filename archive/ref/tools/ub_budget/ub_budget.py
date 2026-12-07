# -*- coding: utf-8 -*-
"""Q1/Q4/Q5: UB working-set accounting for D&C / MRRR / Sturm+inverse-iteration.

All arithmetic is integer, in fp32 words (4 B) unless a line says "ints".
The accounting mirrors the *actual LAPACK data flow* (verified against source):

sstedc(COMPZ='I'|'V')  ->  dlaed0(ICOMPQ=2|1)  ->  dlaed1  ->  dlaed2 (deflate)
                                              ->  dlaed3  (dlaed4 x K + 2 GEMMs)

DLAED1's WORK is documented as (4*N + N**2) reals / IWORK (4*N) ints, where the
N**2 block holds the *compressed copy* Q2 of the non-deflated child columns, and
the DLAED3 work array S -- dimension (N1+1)*K -- is carved out of that same N**2
block (dlaed1.f: IS = (CTOT1+CTOT2)*CUTPNT + (CTOT2+CTOT3)*(N-CUTPNT) + IQ2),
so Q2_used + S <= N**2 by construction.  Hence one N**2 block, not two.
"""

from ub_const import (UB_BYTES, UB_FLOATS, F32, I32, AIV_CORES, n2)


def kb(floats):
    return floats * F32


# ---------------------------------------------------------------- Q1 helpers
def leaf_peak_floats(ell):
    """Bottom-of-tree stage: ssteqr('I', ell, ...) on an ell x ell block.
    Z block ell*ell + WORK(2*(ell-1)) reals."""
    return ell * ell + 2 * (ell - 1)


def merge_peak_floats(m):
    """One D&C merge of a size-m subproblem, LAPACK-shaped and fully resident.

    Q  (accumulated eigenvectors of this node)          m*m
    WORK = 4m + m*m   (IZ m, IDLMDA m, IW m, IQ2 m*m)   m*m + 4m
    d,e of the node (caller arrays)                     2m
    ------------------------------------------------------------------
    total reals                                         2m*m + 6m
    plus IWORK 4m ints.
    """
    return 2 * m * m + 6 * m


def merge_ints(m):
    return 4 * m


def merge_peak_handwritten_floats(m):
    """Same merge, but WITHOUT LAPACK's Q2 copy: the parent block is produced
    into its own buffer while the two children stay untouched.
        2 children  2*(m/2)^2 = m*m/2
        parent      m*m
        O(m) vectors 6m
    = 1.5*m*m + 6m.  This is the coefficient a hand-written kernel pays,
    not LAPACK's 2m^2+6m (which pays for an in-place update of Q)."""
    return (3 * m * m) // 2 + 6 * m


def merge_components(m):
    """Itemised live set at the moment of the DLAED3 GEMM (worst case K=m).

    NOTE: the O(m) part of WORK -- IZ, IDLMDA, IW, one slot -- is the 4m in
    'WORK = 4m + m*m'; the z / dlambda / w vectors must NOT be counted again.
    INDXQ and the CTOT/N1/N2/N12 counters live in IWORK."""
    k = m
    n1 = m // 2
    return [
        ('Q  (node eigenvectors, in/out)', m * m),
        ('Q2 (compressed child columns; WORK N**2 block)', m * m),
        ('S  (DLAED3 work, (N1+1)*K, aliased INSIDE the Q2 block)', (n1 + 1) * k),
        ("secular K x K eigenvectors (aliased at Q(1:K,1:K))", k * k),
        ('WORK O(m) part: IZ + IDLMDA + IW', 4 * m),
        ('d, e of the node (caller arrays)', 2 * m),
    ]


def max_m_that_fits(budget_floats=UB_FLOATS, ints_per_m=4):
    m = 1
    while True:
        tot = kb(merge_peak_floats(m + 1)) + ints_per_m * (m + 1) * I32
        if tot > budget_floats * F32:
            return m
        m += 1


def subtree_in_ub_floats(L):
    """Solve a size-L subproblem *entirely* inside one UB, no GM round trip.

    At each merge you need the two children (2*(L/2)^2 = L^2/2) plus the parent
    block being written (L^2) => 1.5 L^2, plus the O(L) vectors."""
    return 3 * L * L // 2 + 6 * L


def max_subtree_in_ub(budget_floats=UB_FLOATS):
    L = 1
    while kb(subtree_in_ub_floats(L + 1)) <= budget_floats * F32:
        L += 1
    return L


def streamed_root_peak(n, c=32, mode='both_children'):
    """Peak with the root merge streamed from GM (the n*n matrix never resident).

    mode='both_children': both children resident (n/2)^2 each, output columns
                          produced block-wise, width c  ->  n^2/2 + n*c
    mode='one_child'   : one child resident, output produced half-row-wise
                          -> n^2/4 + (n/2)*c
    plus the O(n) secular vectors (6n)."""
    if mode == 'both_children':
        return n * n // 2 + n * c + 6 * n
    return n * n // 4 + (n // 2) * c + 6 * n


# ------------------------------------------------------- Q4: candidate routes
def route_peaks(n, b=32, c=64):
    """Return list of (route, peak_bytes, description-of-what-dominates)."""
    out = []
    # R1a: A resident in UB (single-stage Householder / in-place rotations)
    out.append(('R1a A resident', kb(n * n + 7 * n),
                'A = n*n (+ d,e,tau,tau2)'))
    # R1b: blocked WY Householder, A streamed
    out.append(('R1b WY blocked', kb(n * b + b * b + n * c + 7 * n),
                'panel n*b + T_y b*b + out block n*c (b=%d,c=%d)' % (b, c)))
    # R2: LAPACK-shaped D&C, everything resident
    out.append(('R2 D&C full', kb(merge_peak_floats(n)) + merge_ints(n) * I32,
                'Q n*n + WORK(4n+n*n) + d,e'))
    # R2b: hand-written merge (no Q2 copy), everything resident
    out.append(('R2b D&C hand', kb(merge_peak_handwritten_floats(n)) + merge_ints(n) * I32,
                'children n*n/2 + parent n*n'))
    # R3: D&C with GM-resident Q tree, children-only residency at each node
    out.append(('R3 D&C streamed', kb(streamed_root_peak(n, c, 'both_children')),
                'children n*n/2 + out block n*c'))
    out.append(('R3b D&C streamed', kb(streamed_root_peak(n, c, 'one_child')),
                'one child n*n/4 + out block (n/2)*c'))
    # R4: MRRR  (SSTEMR: 18n reals + 10n ints, plus one output column)
    r4 = kb(18 * n + 4 * n) + 10 * n * I32
    out.append(('R4 MRRR', r4, 'SSTEMR 18n reals + 10n ints + w/d/e + Z column'))
    # R5: SSTEBZ + SSTEIN (4n/3n + 5n/n)
    r5 = kb(4 * n + 5 * n + 2 * n) + (3 * n + n + n) * I32
    out.append(('R5 STEBZ+STEIN', r5, 'SSTEBZ(4n,3n)+SSTEIN(5n,n)+W/IBLOCK/ISPLIT+Z col'))
    # R6: same as R4/R5 but every internal array kept as 2x fp32 (36-46 bit)
    out.append(('R6 R4 x2 prec', 2 * r4, 'two-fp32 for every internal array'))
    out.append(('R6 R5 x2 prec', 2 * r5, 'two-fp32 for every internal array'))
    return out


# ------------------------------------------------- Q5: per-core replication
def replication_table(n):
    """Objects of interest, their size, and whether ONE private copy per core
    fits each core's own 188 416 B UB (UBs are NOT shared across cores)."""
    objs = [
        ('tridiagonal T = d(n)+e(n-1)', 2 * n - 1, 'O(n)'),
        ('RRR LDL^T representation (2n-1)', 2 * n - 1, 'O(n)'),
        ('d, e patched copies (2n)', 2 * n, 'O(n)'),
        ('eigenvalues lambda (n)', n, 'O(n)'),
        ('deflation z vector (n)', n, 'O(n)'),
        ('INDXQ permutation (n)', n, 'O(n)'),
        ('one column of Y or V (n)', n, 'O(n)'),
        ('SSTEMR IWORK (10n ints)', 10 * n, 'O(n)'),
        ('A, one full row slab of 184 rows', 184 * n, 'O(n^1.5)'),
        ('Y / V / Q (n*n)', n * n, 'O(n^2)'),
        ('D&C Q2 block (n*n)', n * n, 'O(n^2)'),
        ('D&C secular K x K (n*n)', n * n, 'O(n^2)'),
    ]
    rows = []
    for name, cnt, cls in objs:
        rows.append((name, cnt, kb(cnt), cls))
    return rows


def fmt_rows(rows, hdr):
    w = max(len(r[0]) for r in rows) + 2
    lines = [hdr]
    for r in rows:
        lines.append('%-*s %10d %12d %9s' % (w, r[0], r[1], r[2], r[3]))
    return '\n'.join(lines)


def main():
    print('=' * 78)
    print('CONSTANTS: UB = %d B = %d fp32 words = %d int words' % (
        UB_BYTES, UB_FLOATS, UB_BYTES // I32))
    print('  one n*n fp32 matrix: n=256 -> %d B, n=200 -> %d B'
          % (kb(n2(256)), kb(n2(200))))
    print('  2*n*n (D&C root merge): n=256 -> %d B (%.3fx UB), n=200 -> %d B (%.3fx UB)'
          % (kb(2 * n2(256)), kb(2 * n2(256)) / UB_BYTES,
             kb(2 * n2(200)), kb(2 * n2(200)) / UB_BYTES))
    print()

    print('-' * 78)
    print('Q1 A) bottom-of-tree stage (ssteqr on a leaf of size ell)')
    for ell in (15, 16, 25, 32, 50, 64):
        print('   ell=%3d  peak = ell^2+2(ell-1) = %8d floats = %8d B  %s'
              % (ell, leaf_peak_floats(ell), kb(leaf_peak_floats(ell)),
                 'OK' if kb(leaf_peak_floats(ell)) <= UB_BYTES else 'OVER'))
    print()

    print('Q1 B) merge stage, fully resident (DLAED1-shaped): 2m^2+6m reals + 4m ints')
    print('   %5s %12s %12s %12s %9s %8s' % ('m', 'floats', 'bytes', 'with ints', 'x UB', 'fits?'))
    for m in (16, 32, 64, 128, 152, 160, 176, 200, 256):
        fl = merge_peak_floats(m)
        tot = kb(fl) + merge_ints(m) * I32
        print('   %5d %12d %12d %12d %9.3f %8s'
              % (m, fl, kb(fl), tot, tot / UB_BYTES, 'YES' if tot <= UB_BYTES else 'NO'))
    mm = max_m_that_fits()
    print('   => largest fully resident merge that fits UB: m = %d (%.1f%% of 256)'
          % (mm, 100.0 * mm / 256))
    hw = 1
    while kb(merge_peak_handwritten_floats(hw + 1)) <= UB_BYTES:
        hw += 1
    print('   => same but WITHOUT the Q2 copy (1.5m^2+6m): m = %d' % hw)
    print()

    print('Q1 C) itemised root-merge live set (n=256, worst case no deflation)')
    for name, cnt in merge_components(256):
        print('   %-58s %8d floats = %9d B' % (name, cnt, kb(cnt)))
    print('   %-58s %8d       = %9d B' % ('IWORK (4m ints)', 1024, 1024 * I32))
    print('   %-58s %8s       = %9d B' % ('d,e of the whole T', '-', kb(2 * 256)))
    print()

    print('Q1 D) how big a subproblem can be solved ENTIRELY inside one UB')
    print('     (1.5*L^2 + 6L: two children L^2/2 + parent L^2)')
    for L in (32, 64, 96, 128, 152, 160, 176, 200):
        fl = subtree_in_ub_floats(L)
        print('   L=%3d %10d floats %10d B %9.3f x UB %s'
              % (L, fl, kb(fl), kb(fl) / UB_BYTES, 'OK' if kb(fl) <= UB_BYTES else 'OVER'))
    print('   => max in-UB subtree: L = %d' % max_subtree_in_ub())
    print()

    print('Q1 E) streamed root merge (n*n never resident)')
    for n in (200, 256):
        for mode in ('both_children', 'one_child'):
            for c in (16, 32, 64):
                fl = streamed_root_peak(n, c, mode)
                print('   n=%3d %-13s c=%3d  peak %7d floats = %8d B  %6.2f%% UB %s'
                      % (n, mode, c, fl, kb(fl), 100.0 * kb(fl) / UB_BYTES,
                         'OK' if kb(fl) <= UB_BYTES else 'OVER'))
    print()

    print('-' * 78)
    print('Q4 routes (b=%d, c=%d)' % (32, 64))
    for n in (256, 200):
        print(' n = %d' % n)
        for name, byt, desc in route_peaks(n):
            print('   %-18s %9d B %7.2fx UB  %-9s %s'
                  % (name, byt, byt / UB_BYTES, 'OVER' if byt > UB_BYTES else 'ok', desc))
        print()

    print('-' * 78)
    print('Q5 per-core replication (UBs are private: the constraint is per-core size)')
    for n in (256, 200):
        print(' n = %d   (one copy per core must be <= %d B; aggregate over %d cores is'
              ' NOT a shared budget)' % (n, UB_BYTES, AIV_CORES))
        print(fmt_rows(replication_table(n), '   %-46s %10s %12s %9s' % (
            'object', 'fp32 words', 'bytes', 'class')))
        print('   aggregate if all %d cores hold T: %d B; of RRR: %d B'
              % (AIV_CORES, AIV_CORES * kb(2 * n - 1), AIV_CORES * kb(2 * n - 1)))
        print()


if __name__ == '__main__':
    main()
