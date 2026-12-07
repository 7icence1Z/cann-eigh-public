# -*- coding: utf-8 -*-
"""LAPACK workspace formulas, transcribed from the reference sources.

Sources (all fetched 2026-11-03, Reference-LAPACK master):
  sstedc : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/sstedc.f
  sstemr : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/sstemr.f
  dlaed0 : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed0.f
  dlaed1 : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/dlaed1.f
  sstein : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/sstein.f
  sstebz : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/sstebz.f
  ssyevd : https://raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/ssyevd.f
  ilaenv : https://www.netlib.org/lapack/lapack_routine/ilaenv.f   (ISPEC=9 -> 25)

Quoted formulas (verbatim semantics from the argument docs / source):

SSTEDC(COMPZ,N,...):
  COMPZ='N' or N<=1 : LWORK>=1, LIWORK>=1
  N<=SMLSIZ(=25)    : LWORK>=2*(N-1), LIWORK>=1
  COMPZ='V'         : LWORK>=1+3N+2N*lgN+4N**2 , LIWORK>=6+6N+5N*lgN
  COMPZ='I'         : LWORK>=1+4N+N**2         , LIWORK>=3+5N
  lg(N) = smallest k with 2**k >= N   (sstedc.f: computed as LGN, then bumped)
  Also: Z itself is a separate LDZ x N array (n*n for eigenvectors).
  Source comment: eigenvalues-only D&C would need 3N+3N**2 reals and
  2+5N+2N*lgN integers, but sstedc uses SSTERF instead.

DLAED0(ICOMPQ=2) : WORK >= 4N + N**2 , IWORK >= 3 + 5N
DLAED0(ICOMPQ=0/1): WORK >= 1+3N+2N*lgN+3N**2, IWORK >= 6+6N+5N*lgN
DLAED1(N,...)    : WORK = 4*N + N**2 reals, IWORK = 4*N ints
                   ("WORK is DOUBLE PRECISION array, dimension (4*N + N**2)")

SSTEMR(JOBZ='V'): WORK >= max(1,18*N) reals, IWORK >= max(1,10*N) ints
SSTEMR(JOBZ='N'): WORK >= max(1,12*N) reals, IWORK >= max(1, 8*N) ints
  Source comment: SSTEMR needs 6N/3N; SLARRE needs 6N/5N; SLARRV needs 12N/7N.

SSTEIN: WORK = 5*N reals, IWORK = N ints, IFAIL = M ints
SSTEBZ: WORK = 4*N reals, IWORK = 3*N ints
SSYEVD(JOBZ='V'): LWORK >= 1 + 6*N + 2*N**2 , LIWORK >= 3 + 5*N
  (its WORK holds: E(N) + TAU(N) + Z(n*n) + SSTEDC's own 1+4N+N**2 )
"""

from ub_const import F32, I32, lg2ceil, SMLSIZ


def sstedc_lwork(n, compz):
    if n <= 1 or compz == 'N':
        return 1
    if n <= SMLSIZ:
        return 2 * (n - 1)
    lgn = lg2ceil(n)
    if compz == 'V':
        return 1 + 3 * n + 2 * n * lgn + 4 * n * n
    return 1 + 4 * n + n * n


def sstedc_liwork(n, compz):
    if n <= 1 or compz == 'N':
        return 1
    if n <= SMLSIZ:
        return 1
    lgn = lg2ceil(n)
    if compz == 'V':
        return 6 + 6 * n + 5 * n * lgn
    return 3 + 5 * n


def dlaed0_lwork(n, icompq):
    lgn = lg2ceil(n)
    if icompq == 2:
        return 4 * n + n * n
    return 1 + 3 * n + 2 * n * lgn + 3 * n * n


def dlaed0_liwork(n, icompq):
    lgn = lg2ceil(n)
    if icompq == 2:
        return 3 + 5 * n
    return 6 + 6 * n + 5 * n * lgn


def dlaed1_lwork(n):
    return 4 * n + n * n


def dlaed1_liwork(n):
    return 4 * n


def sstemr_lwork(n, jobz='V'):
    """sstemr.f:257-258 and :385-390, quoted verbatim:
         SSTEMR needs WORK of size 6*N, IWORK of size 3*N.
         In addition, SLARRE needs WORK of size 6*N, IWORK of size 5*N.
         Furthermore, SLARRV needs WORK of size 12*N, IWORK of size 7*N.
         IF( WANTZ ) THEN  LWMIN = 18*N ; LIWMIN = 10*N
    i.e. nominal 6N+6N+12N = 24N but LWMIN only asks 18N -> LAPACK itself
    reuses 6N between the segments."""
    return 18 * n if jobz == 'V' else 12 * n


def sstemr_liwork(n, jobz='V'):
    """nominal 3N + 5N + 7N = 15N, LIWMIN = 10N (see sstemr_lwork)."""
    return 10 * n if jobz == 'V' else 8 * n


def sstein_lwork(n):
    return 5 * n


def sstein_liwork(n):
    return n


def sstebz_lwork(n):
    return 4 * n


def sstebz_liwork(n):
    return 3 * n


def ssyevd_lwork(n, jobz='V'):
    if n <= 1:
        return 1
    return 2 * n + 1 if jobz == 'N' else 1 + 6 * n + 2 * n * n


def ssyevd_liwork(n, jobz='V'):
    return 1 if (n <= 1 or jobz == 'N') else 3 + 5 * n


ROUTINES = [
    ('SSTEDC(COMPZ=I)', lambda n: sstedc_lwork(n, 'I'), lambda n: sstedc_liwork(n, 'I')),
    ('SSTEDC(COMPZ=V)', lambda n: sstedc_lwork(n, 'V'), lambda n: sstedc_liwork(n, 'V')),
    ('SSYEVD(JOBZ=V) ', lambda n: ssyevd_lwork(n), lambda n: ssyevd_liwork(n)),
    ('DLAED0(ICOMPQ=2)', lambda n: dlaed0_lwork(n, 2), lambda n: dlaed0_liwork(n, 2)),
    ('DLAED1         ', dlaed1_lwork, dlaed1_liwork),
    ('SSTEMR(JOBZ=V)', lambda n: sstemr_lwork(n), lambda n: sstemr_liwork(n)),
    ('SSTEBZ+SSTEIN ', lambda n: sstebz_lwork(n) + sstein_lwork(n),
     lambda n: sstebz_liwork(n) + sstein_liwork(n)),
]


def table(ns=(16, 50, 200, 256)):
    out = []
    out.append('LAPACK declared workspace (real array = 4 B/word, int array = 4 B/word)')
    out.append('')
    hdr = '%-17s %7s %11s %13s %9s %13s %9s' % (
        'routine', 'n', 'LWORK', 'LWORK bytes', 'LIWORK', 'LIWORK bytes', 'total B')
    out.append(hdr)
    out.append('-' * len(hdr))
    for name, lw, liw in ROUTINES:
        for n in ns:
            w, i = lw(n), liw(n)
            out.append('%-17s %7d %11d %13d %9d %13d %9d'
                       % (name, n, w, w * F32, i, i * I32, w * F32 + i * I32))
        out.append('')
    return '\n'.join(out)


if __name__ == '__main__':
    print(table())
