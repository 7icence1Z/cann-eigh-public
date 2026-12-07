#!/usr/bin/env python3
"""Step 4 + Step 5 的取数：现有 12 格等价数据（6 形状 x 5 谱族 x 2 UPLO）
逐位对比「原始副本 vs 打了补丁的副本」的 λ 与 V，并同时抓向量语句条数（耗时代理）。

形状/批大小照抄平台 12 格（run.py 的 CASES）：n=15 bt1, 16 bt1, 50 bt3, 64 bt1, 200 bt2, 256 bt4。
每个 (形状, 族, uplo) 用同一份数据喂两个 exe，比较：
  * λ 数组、V 矩阵的**逐位**是否相同（uint32 视图），以及最大绝对差
  * 三条判据的 occ（=实测/1e-4）
  * EIGH_PHASE_STATS 的 vecOps / vecElems（= 向量语句条数，真机耗时的线性代理）

用法： py -3 step4_bits.py [族列表] [形状列表]
"""
import sys
from pathlib import Path
import numpy as np
import k2lib as K

HERE = Path(__file__).resolve().parent
SHAPES = [(15, 1), (16, 1), (50, 3), (64, 1), (200, 2), (256, 4)]
FAMS = ["random", "cluster", "tight", "laplacian", "scaled"]


def occs(Aa, W, V):
    """对 batch 里每个矩阵算 occ，取最差。"""
    out = []
    for b in range(Aa.shape[0]):
        r = K.judge(Aa[b], None, W[b], V[b]) if False else None
    return None


def main():
    va = "var_a"
    fams = sys.argv[1].split(",") if len(sys.argv) > 1 else FAMS
    shs = [tuple(int(y) for y in x.split("x")) for x in sys.argv[2].split(",")] \
        if len(sys.argv) > 2 else SHAPES
    va = sys.argv[3] if len(sys.argv) > 3 else "var_orig"
    vb = sys.argv[4] if len(sys.argv) > 4 else "var_fix"
    exes = {v: K.build(HERE / v) for v in (va, vb)}
    hdr = (f"{'n':>4} {'bt':>2} {'族':>10} {'u':>2} {'kmax':>5} | {'λ逐位':>6} {'V逐位':>6} | "
           f"{'max|Δλ|':>10} {'max|ΔV|':>10} {'差元素':>8} | {'orig occ(lam/orth/recon)':>26} | "
           f"{'fix occ(lam/orth/recon)':>26} | {'orig vOps':>10} {'fix vOps':>10} {'Δ%':>7}")
    print(hdr); print("-" * len(hdr))
    rows = []
    for (n, bt) in shs:
        for fam in fams:
            for u in (0, 1):
                A, info = K.fam(fam, n, 777, gap=None, scale=1e3)
                A = np.repeat(A[None, :, :], bt, axis=0)          # batch 份同一矩阵
                res = {}
                for v, e in exes.items():
                    Ao, W, V, err = K.run(e, A, u, stats=True)
                    st = K.parse_stats(err)
                    tot = dict(vec_ops=st["vec_ops"], vec_elems=st["vec_elems"], est=st["est"])
                    res[v] = dict(W=W, V=V, st=tot)
                Wo, Wf = res[va]["W"], res[vb]["W"]
                Vo, Vf = res[va]["V"], res[vb]["V"]
                # 判据（逐 batch 取最差）
                oo = [K.judge(A[b], u, Wo[b], Vo[b]) for b in range(bt)]
                of = [K.judge(A[b], u, Wf[b], Vf[b]) for b in range(bt)]
                o1 = max(r["lam"] for r in oo) / K.TOL
                o2 = max(r["orth"] for r in oo) / K.TOL
                o3 = max(r["recon"] for r in oo) / K.TOL
                f1 = max(r["lam"] for r in of) / K.TOL
                f2 = max(r["orth"] for r in of) / K.TOL
                f3 = max(r["recon"] for r in of) / K.TOL
                lwsame, ldlam = K.bits_equal(Wo, Wf)
                lvsame, ldv = K.bits_equal(Vo, Vf)
                ndiff = int((Vo.view(np.uint32) != Vf.view(np.uint32)).sum()) + \
                         int((Wo.view(np.uint32) != Wf.view(np.uint32)).sum())
                km = 1
                for b in range(bt):
                    km = max(km, K.kmax_of(Wo[b])[0])
                vo = res[va]["st"]["vec_ops"]; vf = res[vb]["st"]["vec_ops"]
                d = (100.0 * (vf - vo) / vo) if vo else 0.0
                print(f"{n:>4} {bt:>2} {fam:>10} {u:>2} {km:>5} | "
                      f"{'YES' if lwsame else 'NO':>6} {'YES' if lvsame else 'NO':>6} | "
                      f"{ldlam:>10.3g} {ldv:>10.3g} {ndiff:>8} | "
                      f"{o1:>8.3g}/{o2:>8.3g}/{o3:>8.3g} | "
                      f"{f1:>8.3g}/{f2:>8.3g}/{f3:>8.3g} | {vo:>10} {vf:>10} {d:>+6.2f}%")
                rows.append(dict(n=n, bt=bt, fam=fam, u=u, kmax=km, lwsame=lwsame, lvsame=lvsame,
                                 ldlam=ldlam, ldv=ldv, ndiff=ndiff, occ_o=(o1, o2, o3),
                                 occ_f=(f1, f2, f3), vo=vo, vf=vf))
    print("-" * len(hdr))
    same = sum(1 for r in rows if r["lwsame"] and r["lvsame"])
    print(f"逐位完全一致: {same}/{len(rows)} 格")
    for r in rows:
        if not (r["lwsame"] and r["lvsame"]):
            print(f"  差异格 n={r['n']} bt={r['bt']} {r['fam']} uplo={r['u']} kmax={r['kmax']} "
                  f"max|Δλ|={r['ldlam']:.3g} max|ΔV|={r['ldv']:.3g} 差元素={r['ndiff']} "
                  f"orth occ {r['occ_o'][1]:.3g} -> {r['occ_f'][1]:.3g}")
    print(f"最大 |Δλ| 全表 = {max(r['ldlam'] for r in rows):.3g}；"
          f"最大 |ΔV| 全表 = {max(r['ldv'] for r in rows):.3g}")
    tn = sum(r["vo"] for r in rows); tf = sum(r["vf"] for r in rows)
    print(f"向量语句总数 orig={tn}  fix={tf}  总体 Δ = {100.0*(tf-tn)/tn:+.3f}%")


if __name__ == "__main__":
    main()
