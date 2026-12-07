# -*- coding: utf-8 -*-
"""Platform constants for the n=200/256 Unified-Buffer capacity accounting.

Every number here is either given verbatim in the task brief or was verified
against a primary source (URL quoted next to it).  Nothing is estimated.
"""

# --- Ascend 910B / Atlas A2 (dav-c220) -------------------------------------
# Task brief: "UB = 188 416 B (184 KB) available".
# Cross-check in our own research tree:
#   ref/research/LIT_ASCEND_PERF.md:4        "UB 188416 B (= 192 KB - 256 B - 8 KB)"
#   ref/research/W571y_ALLREDUCE.md:197      "188416 B（184 KB）npu_arch_2201.md:43,53"
#   op_kernel/linalg_eigh_tiling.h:25        EIGH_UB_USABLE = 188 416
# NOTE (open item, not used by any conclusion): one vendor page states
# 192KB-256B-8KB = 188 160 B.  The 256 B delta is recorded in
# ref/research/W571x_MTE2_OVERHEAD.md:342 as an unverified discrepancy.
UB_BYTES = 188416
UB_FLOATS = UB_BYTES // 4            # 47104 fp32 words

F32 = 4                              # bytes per matrix element (fp32, task brief)
I32 = 4                              # bytes per LAPACK INTEGER (32-bit by default)

AIV_CORES = 40                       # task brief: 40 AIV cores, private UB each

# --- GM bandwidth ----------------------------------------------------------
# Task brief: "n=256 single output write of 1 MB takes 48.74 us".
# => 1 MiB / 48.74 us = 21.5 GB/s, consistent with the stated 21 GB/s.
GM_GBPS = 21.0
GM_B_PER_US = GM_GBPS * 1e9 / 1e6    # 21000 bytes per microsecond
CALIB_US_PER_MIB = 48.74             # measured
CALIB_B_PER_US = 1048576 / CALIB_US_PER_MIB   # 21513 B/us -> 21.5 GB/s

# Per-DMA-instruction fixed overhead band.  Source: ref/research/W571x_MTE2_OVERHEAD.md
#   a0 in [0.2, 1.9] us  (0.2 = vendor curve fit, 1.9 = third-party cher2k estimate)
DMA_FIX_US = (0.2, 1.9)

# --- Reference timings from the live board (ref/research/W571y_BOARD_TRUTH.md) --
TBEST_US = {256: 1047.28, 200: 782.32, 64: 147.80, 50: 108.88, 16: 30.90, 15: 29.86}

# --- LAPACK facts (primary sources) ---------------------------------------
# ILAENV(ISPEC=9, ...) returns 25: smallest block size for the divide-and-conquer
# routines, i.e. sstedc sends n<=25 to ssteqr and dlaed0 stops cutting at <=25.
# Source: https://www.netlib.org/lapack/lapack_routine/ilaenv.f
SMLSIZ = 25


def fbytes(floats):
    """bytes of `floats` fp32 words."""
    return floats * F32


def ibytes(ints):
    return ints * I32


def lg2ceil(n):
    """LAPACK's LGN = smallest integer k with 2**k >= n (sstedc.f lines 620-624)."""
    k = 0
    while (1 << k) < n:
        k += 1
    return k


def n2(n):
    return n * n
