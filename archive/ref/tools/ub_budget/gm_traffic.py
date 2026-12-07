# -*- coding: utf-8 -*-
"""Q3/Q1-extra: GM traffic and time for the streaming designs.

Time model: GM_B_PER_US = 21 000 B/us (21 GB/s, as given).
Calibration check: the task's own number "1 MB output write at n=256 = 48.74 us"
=> 1048576/48.74 = 21 513 B/us, i.e. within 2.4% of 21 GB/s.  We report both.
Per-DMA fixed cost (if relevant): a0 in [0.2, 1.9] us per DataCopy instruction,
source ref/research/W571x_MTE2_OVERHEAD.md section 3.2.
"""

from ub_const import (F32, UB_BYTES, GM_B_PER_US, CALIB_B_PER_US,
                      CALIB_US_PER_MIB, DMA_FIX_US, TBEST_US)


def divs(n):
    return [d for d in range(1, n + 1) if n % d == 0]


# --------------------------------------------------------------- blocked GEMM
def gemm_traffic_floats(n, mb, nb, kbt):
    """C(n,n) = A(n,n) * B(n,n) with tiles mb x kbt (A), kbt x nb (B), mb x nb (C).
    C tile stays resident across the k-loop, so C is written exactly once."""
    rd = (n // mb) * (n // nb) * (n // kbt) * (mb * kbt + kbt * nb)
    wr = n * n
    return rd + wr


def gemm_ub_floats(mb, nb, kbt):
    return mb * kbt + kbt * nb + mb * nb


def best_gemm(n, budget_B=176 * 1024, min_dma_B=0):
    """Minimise traffic subject to (A+B+C) tiles <= budget.

    min_dma_B: lower bound on the payload of each DataCopy instruction
    (one A-tile and one B-tile per k-step).  Our own MTE2 gate #3 demands
    >=4 KB per instruction (ref/research/W571x_MTE2_OVERHEAD.md:304);
    with min_dma_B=0 the optimum degenerates to kb=1 (rank-1 streaming),
    which would fire 512 sub-2-KB copies and blow the fixed-cost budget.
    """
    best = None
    for mb in divs(n):
        for nb in divs(n):
            for kbt in divs(n):
                if gemm_ub_floats(mb, nb, kbt) * F32 > budget_B:
                    continue
                if min(mb * kbt, kbt * nb) * F32 < min_dma_B:
                    continue
                fl = gemm_traffic_floats(n, mb, nb, kbt)
                if best is None or fl < best[0]:
                    best = (fl, mb, nb, kbt)
    return best


def pure_stream_floats(n):
    """No tiling at all: for every output column you stream all of A (n^2)."""
    return n * n * n + n * n


# ------------------------------------------------- Q3 option 3B: reflectors
def reflector_sweep_floats(n, c):
    """V = Q*Y without forming Q: sweep the n-1 Householder reflectors over Y.

    Reflectors are stored compactly (lower triangle of A): n(n-1)/2 words.
    Each sweep handles an output column block of width c (resident), reading the
    reflector set once and reading+writing the block twice (in-place).
    Y overwritten in place -> V is the same buffer."""
    refl = n * (n - 1) // 2
    per_block = refl + 2 * n * c
    return (n + c - 1) // c * per_block


def reflector_ub_floats(n, b, c):
    """panel n*b + T_y b*b + output block n*c (+ reflectors streamed)."""
    return n * b + b * b + n * c


# ------------------------------------------------------------- D&C tree cost
def dc_tree_floats(n, leaf):
    """level-by-level GM traffic when the in-UB subtree is size `leaf`:
    per level (read children n^2/2) + (write parents n^2)."""
    levels = 0
    m = leaf
    while m < n:
        m *= 2
        levels += 1
    return levels, levels * (n * n // 2 + n * n)


def us(floats, b_per_us=GM_B_PER_US):
    return floats * F32 / b_per_us


def pipeline(n, leaf, refl_c):
    """End-to-end GM bill for the 'A streamed + D&C + reflector back-transform'
    design.  Returns (bytes, us) plus the itemised parts."""
    tri = 2 * n * n                      # read A + write reflectors in place
    lv, tree = dc_tree_floats(n, leaf)   # D&C merges at/above the in-UB subtree
    back = reflector_sweep_floats(n, refl_c)
    tot = tri + tree + back
    return tot, us(tot), tri, tree, back, lv


def main():
    print('TIME MODEL: 21 GB/s = %d B/us ; calibration %.0f B/us (%.2f us / MiB)'
          % (GM_B_PER_US, CALIB_B_PER_US, CALIB_US_PER_MIB))
    print()

    print('=' * 78)
    print('Q3 (1) V = Q*Y with EXPLICIT Q, tiled from GM (budget 176 KB of UB)')
    print('  %5s %-11s %11s %12s %10s %9s' % ('n', 'tile', 'UB tile B', 'floats', 'bytes', 'us'))
    for n in (256, 200):
        for tag, mindma in (('free', 0), ('>=4KB/dma', 4096), ('>=8KB/dma', 8192)):
            fl, mb, nb, kbt = best_gemm(n, min_dma_B=mindma)
            print('  %5d %-11s %11d %12d %10d %9.1f  (%s)'
                  % (n, '%dx%dx%d' % (mb, nb, kbt), gemm_ub_floats(mb, nb, kbt) * F32,
                     fl, fl * F32, us(fl), tag))
        lb = 3 * n * n
        print('        lower bound (both operands resident is impossible; 3n^2 = read A '
              '+ read B + write C): %d floats = %d B = %.1f us'
              % (lb, lb * F32, us(lb)))
        print('        naive one-column-at-a-time: %d floats = %d B = %.1f us'
              % (pure_stream_floats(n), pure_stream_floats(n) * F32, us(pure_stream_floats(n))))
        print('        + cost of FORMING Q first (another n^3 GEMM): ~%d B = %.1f us'
              % (gemm_traffic_floats(n, n // 2, n // 2, 64) * F32,
                 us(gemm_traffic_floats(n, n // 2, n // 2, 64))))
    print()
    print('  sensitivity, n=256:')
    for mb, nb, kbt in ((64, 64, 64), (128, 128, 64), (128, 128, 32), (64, 128, 64),
                        (128, 64, 64), (256, 64, 32), (32, 32, 32)):
        if gemm_ub_floats(mb, nb, kbt) * F32 > UB_BYTES:
            tag = 'OVER UB'
        else:
            tag = 'ok'
        fl = gemm_traffic_floats(256, mb, nb, kbt)
        print('    %3dx%3dx%3d  UB %7d B  %-8s traffic %9d floats %9d B %8.1f us'
              % (mb, nb, kbt, gemm_ub_floats(mb, nb, kbt) * F32, tag, fl, fl * F32, us(fl)))
    print()

    print('-' * 78)
    print('Q3 (3) V = Q*Y WITHOUT forming Q (reflectors swept over Y in place)')
    print('  %5s %3s %12s %12s %10s %s' % ('n', 'c', 'UB (b=32) B', 'floats', 'bytes', 'us'))
    for n in (256, 200):
        for c in (32, 64, 128, 256):
            fl = reflector_sweep_floats(n, c)
            ub = reflector_ub_floats(n, 32, c)
            print('  %5d %3d %12d %12d %10d %8.1f  %s'
                  % (n, c, ub * F32, fl, fl * F32, us(fl),
                     'UB OVER' if ub * F32 > UB_BYTES else 'ok'))
    print()
    print('  lower bound if V (n*n) were fully resident in UB:')
    for n in (256, 200):
        fl = n * (n - 1) // 2 + n * n
        print('    n=%3d: read reflectors %d + write V %d = %d floats = %d B = %.1f us'
              % (n, n * (n - 1) // 2, n * n, fl, fl * F32, us(fl)))
    print()

    print('-' * 78)
    print('Q1 (3) D&C tree traffic when only sub-blocks are resident')
    for n in (256, 200):
        for leaf in (16, 25, 32, 64, 100, 128):
            if leaf >= n:
                continue
            lv, fl = dc_tree_floats(n, leaf)
            print('    n=%3d leaf=%3d -> %d merge levels, %9d floats = %9d B = %6.1f us  (%.2f%% of tbest %.0f us)'
                  % (n, leaf, lv, fl, fl * F32, us(fl),
                     100.0 * us(fl) / TBEST_US[n], TBEST_US[n]))
        print()

    print('-' * 78)
    print('DMA instruction count for the traffic above (chunk = 8/16/32 KB)')
    for n in (256, 200):
        best = best_gemm(n)[0]
        for chunk_kb in (8, 16, 32):
            ninst = (best * F32) / (chunk_kb * 1024)
            print('   GEMM traffic %d B, chunk %2d KB -> %5.1f DMA instr -> T_fix %.0f..%.0f us'
                  % (best * F32, chunk_kb, ninst, ninst * DMA_FIX_US[0], ninst * DMA_FIX_US[1]))
    print()

    print('=' * 78)
    print('Q3 (2) answers in us, and as a fraction of the current board tbest')
    for n in (256, 200):
        best = best_gemm(n)
        r = reflector_sweep_floats(n, 128)
        print('  n=%d: tbest=%.2f us | explicit-Q %.1f us (%.1f%%) | reflector c=128 %.1f us (%.1f%%)'
              % (n, TBEST_US[n], us(best[0]), 100 * us(best[0]) / TBEST_US[n],
                 us(r), 100 * us(r) / TBEST_US[n]))
    print()

    print('=' * 78)
    print('END-TO-END GM BILL (A streamed in place + D&C tree + reflector back-transform)')
    print('  columns are fp32 WORDS; "bytes" and "us" are the converted values')
    print('  %5s %6s %3s %10s %10s %10s %11s %11s %9s %7s'
          % ('n', 'leaf', 'c', 'tridiag', 'D&C', 'backtr', 'total words', 'bytes', 'us', '%tbest'))
    for n, leaves in ((256, (16, 32, 64, 128)), (200, (25, 50, 100))):
        for leaf in leaves:
            tot, t, tri, tree, back, lv = pipeline(n, leaf, 128)
            print('  %5d %6d %3d %10d %10d %10d %11d %11d %9.1f %6.1f%%'
                  % (n, leaf, 128, tri, tree, back, tot, tot * F32, t,
                     100 * t / TBEST_US[n]))
        print()


if __name__ == '__main__':
    main()
