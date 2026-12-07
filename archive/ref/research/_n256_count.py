# -*- coding: utf-8 -*-
"""n=256 逐相计数模型 + 收益表（只读分析，不改 kernel）。

基线：work\\w646\\pkgB1\\op_kernel\\linalg_eigh.cpp
      md5 b86cd8ebb3b0f99c0c34ebd1340d87e1 / 272 575 B / 6 519 行
路径：n=256 -> aLine=false, smUb=false, n2Ub=false -> TfCtx tGm{nullptr, wsB}
      -> M1DSolve2Gm -> M1DTridiagBulkF32(:5913) + M1DScaleAndDlaed0/M1DDlaed0
      + M1DBacktransformGmVec(:5933)

口径
----
* 所有行号指上述 md5。
* 矢量指令 = 源码级 AscendC:: 调用次数（与 _n200_count.py 同口径）；256-lane 不展开成 4 repeat。
* GM/UB 标量访问 = float 级读写次数（tf_get = 2 读，tf_set = 2 写）。
* 1 榜面单位 = 1800 拍。
"""
import math

N = 256
UNIT = 1800.0
TBEST = [30.83, 145.95, 1046.13, 29.70, 108.08, 752.51,
         30.71, 141.95, 1047.99, 29.74, 108.30, 757.99]
TOUR = [51.01, 185.05, 192802.72, 48.57, 153.15, 12499.16,
        52.41, 198.89, 188021.82, 47.94, 153.58, 12926.98]
BIG = (2, 5, 8, 11)


def tridiag_bulk(n, rows_per_tile=64):
    """M1DTridiagBulkF32 :5702-5886。"""
    vec = ub = gm = 0
    for r0 in range(0, n, rows_per_tile):            # :5721-5741 初始化
        rows = min(rows_per_tile, n - r0)
        ub += 2 * rows * n
    for k in range(0, n - 2):                        # :5744 主循环
        r = n - (k + 1)
        vec += 2 * r                                 # :5811-5825 每行 2 Axpy
        vec += 7 * r                                 # :5841-5869 每行 Muls+6 Axpy
        ub += r + 3 * r + r + max(0, r - 1)          # :5753/:5758/:5764/:5772
        ub += 5 * n                                  # :5796/:5797
        ub += r + r + 4 * r + 3 * r                  # :5817/:5823/:5853-5857/:5867
        ub += 3 * n                                  # :5829/:5830/:5832
        vec += 1                                     # :5839 Axpy(u,v,corr,n)
    gm += n * n                                      # :5729 original[...]
    gm += sum(n - (k + 1) for k in range(0, n - 2))  # :5799 tf_set(VB+k*n+i)
    gm += 2 * n + 4                                  # :5881/:5883 D,E
    fences = 0
    for k in range(0, n - 2):
        r = n - (k + 1)
        fences += 10 * ((r + rows_per_tile - 1) // rows_per_tile) + 4
    return vec, ub, gm, fences


def dc(n, smlsiz=25):
    """M1DDlaed0 :2534-2693 + M1DDlaed3 :1979-2253 + M1DWnormVec :1940-1977。"""
    cur = [n]
    while cur[0] > smlsiz:
        cur = [x for s in cur for x in ((s + 1) // 2, s // 2)]
    leaves = cur
    levels, cur = [], list(leaves)
    while len(cur) > 1:
        cur = [cur[i] + cur[i + 1] for i in range(0, len(cur), 2)]
        levels.append(cur)

    vec = ub = gm = fences = 0
    for m in leaves:                                 # 叶子 16x16 x16
        gm += 2 * (m * m)                            # :2620-2625
        ub += m * m
        rot = int(1.16 * m * m)                      # M1DDsteqr 旋转
        vec += 5 * rot
        fences += rot
        ub += 3 * rot
    for lv in levels:                                # 归并
        for m in lv:
            gm += 8 * (m * m)                        # :2653-2656 + :2662-2665
            ub += 2 * (m * m)
            gm += 4 * (m * m) + 2 * m                # WnormVec :1949/:1952/:1974
            ub += 2 * (m * m) + m
            vec += 5 * m
            fences += 4 * m
            gm += 10 * m * (m - 1)                   # Dlaed3 "类 C" 对循环 :2074-2085
            n1, n2 = m // 2, m - m // 2              # Dlaed3 GEMM1/GEMM2
            kcS = min(((m + 7) // 8) * 8, 128)
            for _ in range((m + kcS - 1) // kcS):
                gm += 4 * n2 * kcS + 2 * n2 + 2 * n2 * (n2 - 1) + 2 * n2 * kcS
                gm += 4 * n1 * kcS + 2 * n1 + 2 * n1 * (n1 - 1) + 2 * n1 * kcS
                ub += 2 * (n2 + n1) * kcS
                vec += n2 * max(n2 - 1, 1) + n1 * max(n1 - 1, 1)
                fences += 6 * (n1 + n2)
            gm += m * m                              # Dlaed2 Q2B 聚集（估）
    gm += 8 * (n * n)                                # :2682-2689 收尾两次转置
    return vec, ub, gm, fences


def back(n, W=128):
    """M1DBacktransformGmVec :5435-5485（kBackW=128 :5433，col0=sub=0）。"""
    vec = ub = gm = fences = 0
    for _ in range((n + W - 1) // W):
        gm += 2 * n * W                              # :5446-5450 装载
        ub += n * W
        fences += 1
        for k in range(0, n - 2):
            m = n - (k + 1) - 1
            ub += 2 * W                              # :5460
            fences += 2                              # :5458 V_S + :5461 S_V
            vec += 2 * m + 1                         # :5466 + :5468 + :5472
            gm += 4 * m                              # :5464 与 :5470 同一地址
        fences += 2
    return vec, ub, gm, fences


def mainbody(n):
    """Process 的 n=256 else 分支 :6423-6503。"""
    ub = 6 * (n + 8)                                 # :6464 it 清零
    ub += n * n                                      # :6493 Q.SetValue
    gm = n * n                                       # :6448 ZB 清零
    gm += n * n                                      # :6474 argmax
    gm += n + n                                      # :6478/:6479 读
    gm += n * n                                      # :6479 写（最坏）
    gm += n * n                                      # :6493 逐元素读 gmQ
    gm += n                                          # :5962 M1DExactSmallRowMode 单列
    return ub, gm, 2 * n


def main():
    tv, tub, tgm, tfen = tridiag_bulk(N)
    dv, dub, dgm, dfen = dc(N)
    bv, bub, bgm, bfen = back(N)
    mub, mgm, mfen = mainbody(N)
    pm = N * N                                       # :5558 Kahan

    rows = [("S1 M1DTridiagBulkF32 :5702-5886", tv, tub, tgm, tfen),
            ("S2 D&C :2534 / M1DDlaed3 :1979", dv, dub, dgm, dfen),
            ("S3 M1DBacktransformGmVec :5435", bv, bub, bgm, bfen),
            ("S4 PostMGSAndNormalizeColsGm :5556", 0, 0, pm, 0),
            ("S5 Process :6423-6503", 0, mub, mgm, mfen)]
    V = sum(r[1] for r in rows)
    U = sum(r[2] for r in rows)
    G = sum(r[3] for r in rows)
    F = sum(r[4] for r in rows)
    print("=" * 78)
    print("n=256 分相静态计数（每核每矩阵，md5 b86cd8e）")
    print("=" * 78)
    print(f"{'phase':40s} {'vec':>10s} {'UBsc':>10s} {'GMsc':>10s} {'drain':>8s}")
    for nm, a, b, c, d in rows:
        print(f"{nm:40s} {a:10d} {b:10d} {c:10d} {d:8d}")
    print("-" * 78)
    print(f"{'TOTAL':40s} {V:10d} {U:10d} {G:10d} {F:8d}")
    print(f"\n[交叉核对] SCALAR_GM_AUDIT(md5 58DCFC50) 实测 GM = 5 447 388")
    print(f"           本轮 b86cd8e 独立复算 = {G}   差 {100*(G-5447388)/5447388:+.1f}%")

    t200, t256 = 12499.16, 192802.72
    c200, c256 = t200 * UNIT, t256 * UNIT
    print("\n" + "=" * 78)
    print("六量对照")
    print("=" * 78)
    print(f"{'量':26s} {'n=200':>14s} {'n=256':>14s} {'比':>8s}")
    for nm, a, b in (("矢量指令", 287900, V), ("标量 UB 访问", 220000, U),
                     ("GM 标量访问", 0, G), ("排空对", 19899, F),
                     ("干活核", 3, 4)):
        print(f"{nm:26s} {a:14d} {b:14d} {(b/a if a else float('nan')):8.3f}")
    for nm, a, b in (("榜面 t", t200, t256), ("拍", c200, c256),
                     ("每矢量指令拍数", c200 / 287900, c256 / V),
                     ("每 GM 标量拍数", float('nan'), c256 / G)):
        print(f"{nm:26s} {a:14.2f} {b:14.2f} {(b/a if a==a and a else float('nan')):8.3f}")

    print("\n" + "=" * 78)
    print("自洽性 T = a*GM + b*UB + c*Drain + v*Vec   (b=21, c=353, v=20)")
    print("=" * 78)
    b_, c_, v_ = 21.0, 353.0, 20.0
    a256 = (c256 - b_ * U - c_ * F - v_ * V) / G
    print(f"n=256 反解 GM 单价 a = {a256:.2f} 拍/次")
    for nm, val in (("GM 标量", a256 * G), ("UB 标量", b_ * U), ("排空", c_ * F),
                    ("矢量", v_ * V)):
        print(f"  {nm:10s} {val/1e6:8.1f}e6 拍 = {val/c256*100:5.1f}%")
    sp = c256 / (b_ * U + c_ * F + v_ * V)
    print(f"\n[Amdahl] 全部 GM 标量 -> 免费 DMA：上限 {sp:.2f}x  => r 184.30 -> {184.30/sp:.1f}")

    print("\n" + "=" * 78)
    print("收益表  score = (1/12)*sum 100/(1+log_1.5(t/tbest))")
    print("=" * 78)

    def csf(i, tour=TOUR):
        return 100.0 / (1.0 + math.log(tour[i] / TBEST[i], 1.5))

    base = sum(csf(i) for i in range(12)) / 12.0
    print(f"现状 Σ4大格={sum(csf(i) for i in BIG):.4f}  总分={base:.4f}  (榜面 36.97)")
    print(f"\n{'情形':32s} {'c3':>7s} {'c9':>7s} {'S4big':>8s} {'total':>8s} {'delta':>8s}")

    def rep(label, r):
        p = list(TOUR)
        p[2] = r * TBEST[2]
        p[8] = r * TBEST[8]
        tot = sum(csf(i, p) for i in range(12)) / 12.0
        b4 = sum(csf(i, p) for i in BIG)
        print(f"{label:32s} {csf(2,p):7.3f} {csf(8,p):7.3f} {b4:8.3f} {tot:8.4f} {tot-base:+8.4f}")

    rep("now r=184.30/179.41", 184.30)
    rep("r=92 (cores x2)", 92.0)
    rep("r=46 (cores x4)", 46.0)
    rep("r=16.6 (n=200 level)", 16.6)
    rep("r=8", 8.0)
    print()
    for pct in (0.024, 0.25, 0.50, 1.0):
        s = 1.0 / (1.0 - pct * (a256 * G / c256))
        rep(f"GMsc -{pct*100:.1f}% => {s:.2f}x", 184.30 / s)
    print("\n其它杠杆（项目既定）：blockDim +5.12 / 阶段A +2.84 / 八小格r<=1.3 +7.005")


if __name__ == "__main__":
    main()
