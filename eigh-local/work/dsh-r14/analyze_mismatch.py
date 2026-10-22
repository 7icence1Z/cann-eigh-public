#!/usr/bin/env python3
"""本地 CPU 仿真输出 vs numpy golden 的失配结构分析（方向③ 报告 §2.2/§2.3/§2.4 数据来源）。

用法: /home/wzh/go/cannjudge/pyvenv/bin/python work/dsh-r14/analyze_mismatch.py <sim_out.txt>
判据与平台同口径: rtol=atol=5e-3
"""
import sys
import numpy as np

RTOL = ATOL = 5e-3


def main(path):
    with open(path) as fh:
        head = fh.readline().split()
        n, batch, uplo, seed = (int(head[0]), int(head[1]), int(head[2]), int(head[3]))
        vals = [float(x) for x in fh]
    it = iter(vals)
    print(f"n={n} batch={batch} uplo={uplo} seed={seed}")
    tot_el = tot_mism = 0
    tot_mism_w = 0
    rows = []
    for b in range(batch):
        A = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        w = np.array([next(it) for _ in range(n)])
        V = np.array([next(it) for _ in range(n * n)]).reshape(n, n)
        lam, Q = np.linalg.eigh(A, UPLO=("L" if uplo == 0 else "U"))

        tol = ATOL + RTOL * np.abs(Q)
        r = np.abs(V - Q) / tol
        mism = r > 1.0
        tolw = ATOL + RTOL * np.abs(lam)
        rw = np.abs(w - lam) / tolw
        mism_w = rw > 1.0

        tot_el += Q.size
        tot_mism += int(mism.sum())
        tot_mism_w += int(mism_w.sum())

        coln = np.linalg.norm(V, axis=0)
        orth = np.abs(V.T @ V - np.eye(n)).max()
        badcols = [j for j in range(n) if mism[:, j].sum() > 0]
        flips = sum(1 for j in range(n) if np.dot(V[:, j], Q[:, j]) < 0)

        if mism.sum() or mism_w.sum():
            rows.append((b, 1 - mism.mean(), int(mism.sum()), orth, badcols,
                         [round(float(coln[j]), 4) for j in badcols], flips,
                         float(coln[n - 1]), float(r.max()), float(rw.max())))
        else:
            print(f"  b={b:3d} PASS (orth={orth:.2e}, col{n-1} norm={coln[n-1]:.6f})")

    if rows:
        print(f"\n{'batch':>5} {'pr_V':>9} {'mism':>6} {'||VtV-I||':>10} "
              f"{'badcols':>10} {'||v_bad||':>12} {'flip':>5} {'||col_n||':>9} {'r_max':>7} {'rw_max':>8}")
        for (b, pr, mm, orth, bc, bn, fl, cn, rm, rwm) in rows:
            print(f"{b:>5} {pr:>9.6f} {mm:>6} {orth:>10.4f} {str(bc):>10} "
                  f"{str(bn):>12} {fl:>5} {cn:>9.4f} {rm:>7.2f} {rwm:>8.2e}")

    print(f"\n汇总: 失配元素 {tot_mism}/{tot_el} = {100*tot_mism/tot_el:.4f}%  "
          f"(V);  w 失配 {tot_mism_w}/{batch*n}")
    print(f"  逐 batch 平均 pr_V ≈ {1-tot_mism/tot_el:.6f}")
    print(f"  FAIL batch 数 = {len(rows)}/{batch}")
    # 整列签名: 失配数 / n
    if tot_mism:
        print(f"  失配元素/n = {tot_mism/n:.2f} 列（整数倍 => 整列失配签名）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
