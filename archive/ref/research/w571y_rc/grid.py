#!/usr/bin/env python3
"""Grid: pkgB1 vs pkgB2 (hostsim MT) on the 12 judge cells' shapes.
Reports bitwise equality of W/V plus the three criteria for each variant.
"""
import sys, time
import numpy as np
import rc

CELLS = [(16,1),(64,4),(256,4),(15,1),(50,3),(200,3)]
def blocks_for(n):
    # op_host:139-142  parWide = (n > 64 && n <= 200) -> num_cores_aiv(40) else 20
    return 40 if (n > 64 and n <= 200) else 20

def main(shapes=None, seeds=(12345, 777), fams=("random",)):
    e1 = rc.build("B1"); e2 = rc.build("B2")
    print("exe B1", e1, flush=True); print("exe B2", e2, flush=True)
    shapes = shapes or CELLS
    rows = []
    for fam in fams:
        for (n, batch) in shapes:
            for seed in seeds:
                gap = 1e-4 if fam == "clu2" else None
                A = rc.batch_of(n, batch, fam, seed, gap)
                b = blocks_for(n)
                t0 = time.time()
                W1, V1, _ = rc.run(e1, A, 0, b, "B1")
                W2, V2, _ = rc.run(e2, A, 0, b, "B2")
                bitW = np.array_equal(W1.view(np.uint32), W2.view(np.uint32))
                bitV = np.array_equal(V1.view(np.uint32), V2.view(np.uint32))
                # criteria, worst batch
                c1 = [rc.crit(A[j], 0, W1[j], V1[j]) for j in range(batch)]
                c2 = [rc.crit(A[j], 0, W2[j], V2[j]) for j in range(batch)]
                def worst(c, k): return max(x[k] for x in c)
                # elementwise vs scipy
                em1 = []; em2 = []
                for j in range(batch):
                    wr, vr = rc.ref(A[j], 0)
                    okV1, okW1, _ = rc.elem_match(V1[j], W1[j], vr, wr)
                    okV2, okW2, _ = rc.elem_match(V2[j], W2[j], vr, wr)
                    em1.append((int((~okV1).sum()), int((~okW1).sum())))
                    em2.append((int((~okV2).sum()), int((~okW2).sum())))
                print("fam=%-6s n=%-4d batch=%-2d seed=%-6d b=%-2d bitW=%d bitV=%d | "
                      "B1 lam=%.3e orth=%.3e rec=%.3e badV=%s badW=%s | "
                      "B2 lam=%.3e orth=%.3e rec=%.3e badV=%s badW=%s  (%.1fs)"
                      % (fam, n, batch, seed, b, bitW, bitV,
                         worst(c1,"lam"), worst(c1,"orth"), worst(c1,"recon"),
                         [x[0] for x in em1], [x[1] for x in em1],
                         worst(c2,"lam"), worst(c2,"orth"), worst(c2,"recon"),
                         [x[0] for x in em2], [x[1] for x in em2], time.time()-t0), flush=True)
                rows.append((fam, n, batch, seed, bitW, bitV))
    print("ALL BITWISE EQUAL:", all(r[4] and r[5] for r in rows), "cells", len(rows), flush=True)

if __name__ == "__main__":
    shapes = None
    if len(sys.argv) > 1:
        shapes = [tuple(int(y) for y in x.split("x")) for x in sys.argv[1].split(",")]
    fams = sys.argv[2].split(",") if len(sys.argv) > 2 else ["random"]
    main(shapes, fams=fams)
