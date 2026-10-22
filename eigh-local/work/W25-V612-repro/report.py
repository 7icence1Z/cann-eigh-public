#!/usr/bin/env python3
"""VP-612 统计器：读 sim 输出，按平台口径（rtol=atol=5e-3）统计
  反号整列数/总列、反号元素数/总元素、pr_V、lambda_relmax、NaN。
  用法: python3 report.py <sim_out.txt> [--json <out.json>] [--label <name>]
"""
import json
import sys

import numpy as np

RTOL = ATOL = 5e-3


def load(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = int(head[0]), int(head[1]), int(head[2]), int(head[3])
        vals = [float(x) for x in fh]
    it = iter(vals)
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        yield b, A, w, V
    return n, batch, uplo, seed


def analyze(n, b, A, w, V, uplo):
    # 平台口径：A 先量化到 f32 再算 golden（sim 的 kernel 输入就是 f32）
    A32 = A.astype(np.float32).astype(np.float64)
    lam, Q = np.linalg.eigh(A32, UPLO=("L" if uplo == 0 else "U"))
    nan = (not np.all(np.isfinite(w))) or (not np.all(np.isfinite(V)))
    mism = ~np.isclose(V, Q, rtol=RTOL, atol=ATOL)
    per_col = mism.sum(axis=0)
    dots = np.array([float(np.dot(V[:, j], Q[:, j])) for j in range(n)])
    neg = dots < 0
    full_flip = [j for j in range(n) if neg[j] and per_col[j] == n]
    part_flip = [j for j in range(n) if neg[j] and 0 < per_col[j] < n]
    noflip_mism = [j for j in range(n) if (not neg[j]) and per_col[j] > 0]
    mixed = [j for j in range(n) if abs(dots[j]) < 0.9]
    er = float(mism.mean())
    # λ 侧
    lam_rel = float(np.max(np.abs(w - lam) / np.maximum(np.abs(lam), 1e-30)))
    lam_abs = float(np.max(np.abs(w - lam)))
    lam_span = float(np.max(np.abs(lam))) if np.all(np.isfinite(lam)) else float("nan")
    # 谱最小间隔（相对 ‖A‖₂）
    dl = np.diff(lam)
    min_gap_rel = float(np.min(np.abs(dl)) / max(lam_span, 1e-300)) if n > 1 else 0.0
    rec = dict(
        batch=b, nan=bool(nan),
        n_full_flip=len(full_flip), n_part_flip=len(part_flip),
        n_noflip_mism=len(noflip_mism), n_mixed=len(mixed),
        flip_cols=full_flip + part_flip,
        elem_flip=int(per_col[full_flip].sum() + per_col[part_flip].sum()),
        mism=int(mism.sum()), total=int(mism.size),
        col_flip_rate=len(full_flip) / float(n),
        elem_flip_rate=int(per_col[full_flip].sum()) / float(n * n),
        pr_V=1.0 - er, er=er,
        lam_relmax=lam_rel, lam_absmax=lam_abs, lam_span=lam_span,
        min_gap_rel=min_gap_rel,
        dots_min=float(dots.min()),
    )
    return rec


def main():
    path = sys.argv[1]
    label = None
    jsonout = None
    if "--label" in sys.argv:
        label = sys.argv[sys.argv.index("--label") + 1]
    if "--json" in sys.argv:
        jsonout = sys.argv[sys.argv.index("--json") + 1]
    n, batch, uplo, seed = load_head(path)
    recs = [analyze(n, b, A, w, V, uplo) for b, A, w, V in load(path)]
    sum_full = sum(r["n_full_flip"] for r in recs)
    sum_part = sum(r["n_part_flip"] for r in recs)
    tot_cols = n * batch
    elem_flip = sum(r["elem_flip"] for r in recs)
    mism = sum(r["mism"] for r in recs)
    tot_el = n * n * batch
    out = dict(
        label=label, path=path, n=n, batch=batch, uplo=uplo, seed=seed,
        nan_any=any(r["nan"] for r in recs),
        full_flip_cols=sum_full, part_flip_cols=sum_part, total_cols=tot_cols,
        col_flip_rate=sum_full / float(tot_cols),
        elem_flip=elem_flip, total_elems=tot_el,
        elem_flip_rate=elem_flip / float(tot_el),
        pr_V=1.0 - mism / float(tot_el), mism=mism,
        lam_relmax_max=max(r["lam_relmax"] for r in recs),
        min_gap_rel_min=min(r["min_gap_rel"] for r in recs),
        lam_span=max(r["lam_span"] for r in recs),
        per_batch=recs,
    )
    print(f"[{label}] n={n} b={batch} uplo={uplo} seed={seed} nan={out['nan_any']}")
    print(f"   整列反号={sum_full}/{tot_cols}={out['col_flip_rate']:.2%}  "
          f"部分反号列={sum_part}  反号元素={elem_flip}/{tot_el}={out['elem_flip_rate']:.2%}  "
          f"pr_V={out['pr_V']:.6f}  λ_relmax={out['lam_relmax_max']:.3e}  "
          f"λspan={out['lam_span']:.3e}  mingap_rel={out['min_gap_rel_min']:.3e}")
    for r in recs:
        print(f"     b{r['batch']}: fullflip={r['n_full_flip']} partflip={r['n_part_flip']} "
              f"noflip_mism={r['n_noflip_mism']} mixed(|dot|<0.9)={r['n_mixed']} "
              f"mism={r['mism']}/{r['total']} pr_V={r['pr_V']:.6f} "
              f"λrel={r['lam_relmax']:.3e} mingap_rel={r['min_gap_rel']:.3e} nan={r['nan']}")
    if jsonout:
        with open(jsonout, "w") as fh:
            json.dump(out, fh, indent=1)
    return 0


def load_head(path):
    with open(path) as fh:
        h = fh.readline().split()
    return int(h[0]), int(h[1]), int(h[2]), int(h[3])



def main_and_capture(path, label=""):
    """供 sweep.py 调用：返回统计 dict（不打印）。"""
    n, batch, uplo, seed = load_head(path)
    recs = [analyze(n, b, A, w, V, uplo) for b, A, w, V in load(path)]
    sum_full = sum(r["n_full_flip"] for r in recs)
    sum_part = sum(r["n_part_flip"] for r in recs)
    tot_cols = n * batch
    elem_flip = sum(r["elem_flip"] for r in recs)
    mism = sum(r["mism"] for r in recs)
    tot_el = n * n * batch
    return dict(
        label=label, path=path, n=n, batch=batch, uplo=uplo, seed=seed,
        nan_any=any(r["nan"] for r in recs),
        full_flip_cols=sum_full, part_flip_cols=sum_part, total_cols=tot_cols,
        col_flip_rate=sum_full / float(tot_cols),
        elem_flip=elem_flip, total_elems=tot_el,
        elem_flip_rate=elem_flip / float(tot_el),
        pr_V=1.0 - mism / float(tot_el), mism=mism,
        lam_relmax_max=max(r["lam_relmax"] for r in recs),
        min_gap_rel_min=min(r["min_gap_rel"] for r in recs),
        lam_span=max(r["lam_span"] for r in recs),
        per_batch=recs,
    )

if __name__ == "__main__":
    sys.exit(main())
