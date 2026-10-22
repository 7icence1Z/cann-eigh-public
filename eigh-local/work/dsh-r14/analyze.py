#!/usr/bin/env python3
"""Deep per-element analysis of a sim output vs numpy golden.

Reports:
  - distribution of |w-lam|/(atol+rtol*|lam|)  and |V-Q|/(atol+rtol*|Q|)
  - how many elements exceed 1.0
  - error concentration per eigenvector column (number of bad elements per column)
  - eigenvalue gap structure: cluster detection at various tolerances
  - whether the bad columns lie inside degenerate/clustered subspaces
"""
import sys
import numpy as np

RTOL = ATOL = 5e-3


def analyze(path, verbose=True):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    rows = []
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

        denomV = ATOL + RTOL * np.abs(Q)
        rV = np.abs(V - Q) / denomV
        denomW = ATOL + RTOL * np.abs(lam)
        rW = np.abs(w - lam) / denomW

        mismV = rV > 1.0
        mismW = rW > 1.0
        # per-column bad counts
        colbad = mismV.sum(axis=0)
        nbadcols = int((colbad > 0).sum())

        # eigenvalue gap structure
        gaps = np.diff(lam)
        scale = max(np.abs(lam).max(), 1e-30)

        row = dict(
            b=b, n=n,
            erV=mismV.sum() / Q.size, erW=mismW.sum() / lam.size,
            nbadv=int(mismV.sum()), nbadw=int(mismW.sum()),
            nbadcols=nbadcols,
            colbad=colbad,
            rV=rV, rW=rW, lam=lam, w=w, gaps=gaps,
            maxrV=float(rV.max()), maxrW=float(rW.max()),
            # rV restricted to mismatching elements
            rVbad=float(rV[mismV].max()) if mismV.any() else 0.0,
            rVbadmin=float(rV[mismV].min()) if mismV.any() else 0.0,
            # how far from tolerance is the worst elem? ratio
            worst_over=rV.max(),
            gaps_rel=gaps / max(np.abs(lam).max(), 1e-30),
            min_gap_rel=float((gaps / max(np.abs(lam).max(), 1e-30)).min()),
        )
        rows.append(row)
        if verbose:
            print(f"  [b{b}] errV={row['erV']:.5f} badV={row['nbadv']}/{Q.size} "
                  f"badW={row['nbadw']} badcols={nbadcols}/{n} "
                  f"maxr_V={row['maxrV']:.4g} maxr_w={row['maxrW']:.4g} "
                  f"min_gap/|lam|max={row['min_gap_rel']:.3e}")
    return rows


def cluster_report(rows, tol_list=(1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2)):
    print("\n=== cluster structure (relative gap < tol × |lam|max) ===")
    for tol in tol_list:
        tot_cols_in_clusters = 0
        tot_clusters = 0
        tot_cols = 0
        badcols_in_clusters = 0
        badcols_total = 0
        for r in rows:
            lam = r['lam']
            scale = np.abs(lam).max()
            gaps = np.diff(lam) / scale
            # cluster membership: columns joined when consecutive gap < tol
            memb = np.zeros(len(lam), dtype=int)
            cid = 0
            memb[0] = 0
            for i, g in enumerate(gaps):
                if g < tol:
                    memb[i + 1] = cid
                else:
                    cid += 1
                    memb[i + 1] = cid
            sizes = np.bincount(memb)
            ncl = int((sizes > 1).sum())
            cols_in = int(sizes[sizes > 1].sum())
            tot_cols_in_clusters += cols_in
            tot_clusters += ncl
            tot_cols += len(lam)
            bad = r['colbad'] > 0
            badcols_total += int(bad.sum())
            badcols_in_clusters += int((bad & (sizes[memb] > 1)).sum())
        print(f"  tol={tol:8.1e}: clusters={tot_clusters:4d} cols_in_clusters="
              f"{tot_cols_in_clusters:5d}/{tot_cols:5d} "
              f"({100.0*tot_cols_in_clusters/max(tot_cols,1):5.1f}%)  "
              f"badcols={badcols_total:4d} of which in clusters={badcols_in_clusters:4d}"
              f" ({100.0*badcols_in_clusters/max(badcols_total,1):5.1f}%)")


def main():
    paths = sys.argv[1:]
    allrows = []
    for p in paths:
        print(f"### {p}")
        rows = analyze(p, verbose=True)
        allrows += rows
    cluster_report(allrows)

    # aggregate error-margin statistics
    print("\n=== aggregate element margin r = |diff|/(atol+rtol|golden|) ===")
    for tag, key in (("V", 'rV'), ("w", 'rW')):
        allr = np.concatenate([r[key].ravel() for r in allrows])
        nb = int((allr > 1.0).sum())
        print(f"  {tag}: N={allr.size} exceed1.0={nb} ({100.0*nb/allr.size:.4f}%) "
              f"max={allr.max():.4g} p99.999={np.percentile(allr,99.999):.4g} "
              f"p99.99={np.percentile(allr,99.99):.4g} p99.9={np.percentile(allr,99.9):.4g}")
        if nb:
            bad = allr[allr > 1.0]
            print(f"      bad elems: min={bad.min():.4g} median={np.median(bad):.4g} "
                  f"max={bad.max():.4g}")
            # how many are only barely over 1.0?
            for thr in (1.0, 1.1, 1.5, 2.0, 5.0, 10.0, 100.0):
                pass
            print(f"      count in (1,1.1]={int(((bad>1)&(bad<=1.1)).sum())} "
                  f"(1.1,2]={int(((bad>1.1)&(bad<=2)).sum())} "
                  f"(2,10]={int(((bad>2)&(bad<=10)).sum())} "
                  f"(10,100]={int(((bad>10)&(bad<=100)).sum())} "
                  f">100={int((bad>100).sum())}")

    print("\n=== per-column bad-element counts (V), aggregated ===")
    allcol = np.concatenate([r['colbad'] for r in allrows])
    print(f"  total columns={allcol.size} columns with >=1 bad={int((allcol>0).sum())} "
          f"({100.0*(allcol>0).sum()/allcol.size:.2f}%)")
    print(f"  bad-element count per bad column: "
          f"{np.percentile(allcol[allcol>0], [0,25,50,75,100]).tolist() if (allcol>0).any() else 'none'}")
    import collections
    print("  histogram of bad-count per column:",
          dict(sorted(collections.Counter(allcol.tolist()).items())))


if __name__ == "__main__":
    main()
