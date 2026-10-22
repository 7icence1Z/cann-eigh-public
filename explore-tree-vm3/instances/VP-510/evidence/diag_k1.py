#!/usr/bin/env python3
# VP-510 diagnostic: is the C++ K1 replica actually faithful to LAPACK sgeqrf+sormqr+strtrs?
# Compares, for a few small cases (where J1 showed scipy's manual chain is bit-equal to sgels),
#   (a) dump/<case>_K1.bin   (C++ plain-LAPACK-order chain)
#   (b) scipy manual chain    (sgeqrf -> sormqr -> strtrs, float32)
#   (c) sgels golden          (from the .bin file)
# and reports max abs diff / bad counts per pair. Same for K0.
import argparse
import pathlib

import numpy as np
from scipy.linalg import lapack as L


def manual_chain32(A, B):
    a = np.array(A, dtype=np.float32, order="F", copy=True)
    b = np.array(B, dtype=np.float32, order="F", copy=True)
    m, n = a.shape
    qr, tau, _w, info = L.sgeqrf(a)
    assert info == 0
    lw = int(L.sormqr("L", "T", qr, tau, b, -1)[1][0])
    c, _w2, info2 = L.sormqr("L", "T", qr, tau, b, lw)
    assert info2 == 0
    r = np.triu(qr[:n, :n]).astype(np.float32)
    rhs = np.ascontiguousarray(c[:n, :]).astype(np.float32)
    x, info3 = L.strtrs(r, rhs, lower=0, trans=0, unitdiag=0)
    assert info3 == 0
    return x.astype(np.float32)


def bad_count(x, g, n, k):
    g = g.reshape(n, k)
    x = x.reshape(n, k)
    tol = 1e-4 + 1e-4 * np.abs(g)
    d = np.abs(x.astype(np.float64) - g.astype(np.float64))
    return int(np.sum(d > tol)), float(d.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--max-cases", type=int, default=6)
    args = ap.parse_args()
    cases = []
    for line in (pathlib.Path(args.data) / "cases.txt").read_text().splitlines():
        if not line.strip():
            continue
        nm, m, n, k, b, sd, path = line.split()
        cases.append((nm, int(m), int(n), int(k), int(b), int(sd), path))
    print(f"{'case':<10}{'b':>3} {'K1-vs-manual':>22} {'K1-vs-sgels':>22} {'K0-vs-sgels':>22}")
    print(f"{'':<10}{'':>3} {'maxabs  bad':>22} {'maxabs  bad':>22} {'maxabs  bad':>22}")
    nshow = 0
    for (nm, m, n, k, batch, sd, path) in cases:
        with open(path, "rb") as f:
            hdr = np.fromfile(f, dtype=np.int32, count=4)
            assert tuple(hdr) == (m, n, k, batch)
            A = np.fromfile(f, dtype=np.float32, count=batch * m * n).reshape(batch, m, n)
            B = np.fromfile(f, dtype=np.float32, count=batch * m * k).reshape(batch, m, k)
            G = np.fromfile(f, dtype=np.float32, count=batch * n * k).reshape(batch, n, k)
        for b in range(batch):
            if nshow >= args.max_cases:
                return
            nshow += 1
            k1 = np.fromfile(f"{args.dump}/{nm}_{sd}_{b}_K1.bin", dtype=np.float32)
            k0 = np.fromfile(f"{args.dump}/{nm}_{sd}_{b}_K0.bin", dtype=np.float32)
            man = manual_chain32(A[b], B[b]).reshape(-1)
            d1 = np.abs(k1.astype(np.float64) - man.astype(np.float64)).max()
            b1 = int(np.sum(np.abs(k1.astype(np.float64) - man.astype(np.float64))
                            > 1e-4 + 1e-4 * np.abs(man.astype(np.float64))))
            badk1, dk1 = bad_count(k1, G[b], n, k)
            badk0, dk0 = bad_count(k0, G[b], n, k)
            print(f"{nm:<10}{b:>3} {d1:9.3e} {b1:6d}   {dk1:9.3e} {badk1:6d}   {dk0:9.3e} {badk0:6d}")


if __name__ == "__main__":
    main()
