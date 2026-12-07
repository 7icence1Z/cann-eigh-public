# -*- coding: utf-8 -*-
"""W571y TBEST-FLOOR part 4: final decision tables (excess-reduction normalisation)."""
import math
LN15 = math.log(1.5)
def cs(r): return 100.0/(1.0+math.log(r)/LN15)

CEL = [
    (1, 16, 30.83, 51.01, 1.1126, 1.0331),
    (2, 64, 145.95, 185.05, 1.0066, 1.2626),
    (4, 15, 29.70, 48.57, 1.0973, 1.0306),
    (5, 50, 108.08, 153.15, 1.0, 1.3570),
    (7, 16, 30.71, 52.41, 1.1276, 1.0287),
    (8, 64, 141.95, 198.89, 1.0098, 1.3100),
    (10, 15, 29.74, 47.94, 1.0921, 1.0225),
    (11, 50, 108.30, 153.58, 1.0, 1.3318),
]
print("="*128)
print("S14  ★核心判决表：把「差多少」归一化成「超额 c 还必须砍掉百分之几」")
print("="*128)
h = (f"{'i':>3} {'n':>4} {'tbest':>8} {'t_ours':>8} {'c=t-tb':>8} {'r':>7} | "
     f"{'目标1.2tbest':>11} {'需砍绝对':>8} {'占t':>7} {'占c':>7} | "
     f"{'前沿t':>8} {'其c':>7} {'已砍c%':>7} {'需砍/已砍':>9} | {'raxis':>7}")
print(h); print("-"*128)
rows = []
for i, n, tb, t, r1, r2 in CEL:
    c = t - tb
    tgt = 1.2*tb
    need_abs = t - tgt
    need_frac_t = need_abs/t
    need_frac_c = need_abs/c
    best = min(r1, r2)
    bv = best*tb
    cv = bv - tb
    got = 1 - cv/c
    rows.append((need_frac_c, need_frac_t, i, n, tb, t, c, t/tb, tgt, need_abs, bv, cv, got, got/need_frac_c))
for need_frac_c, need_frac_t, i, n, tb, t, c, r, tgt, na, bv, cv, got, ratio in rows:
    print(f"{i:>3} {n:>4} {tb:>8.2f} {t:>8.2f} {c:>8.2f} {r:>7.4f} | "
          f"{tgt:>11.2f} {na:>8.2f} {need_frac_t:>6.1%} {need_frac_c:>6.1%} | "
          f"{bv:>8.2f} {cv:>7.2f} {got:>6.1%} {ratio:>9.3f} | {r/1.2:>7.4f}")
print("\n列义: 需砍绝对 = t - 1.2*tbest ; 占t = 绝对/我方t ; 占c = 绝对/超额c ;")
print("      '前沿t' = min(rank1,rank2) 的实测 t ; 其c = 该实现自己的超额 ; 已砍c% = 1-其c/我方c")
print("      需砍/已砍 = (我需要砍的c比例)/(可见前沿已砍的c比例) ; <1 => 目标比已被做到的事更容易")

print("\n" + "="*128)
print("S15  ★「每关闭 1% 超额」的分值 —— 决定『按比例生效的杠杆』该先做哪格")
print("="*128)
print(f"{'i':>3} {'n':>4} {'dscore/dt':>10} {'c':>8} {'dscore/d(100%c)':>16} {'vs n=15 基准':>12}")
vals = []
for i, n, tb, t, r1, r2 in CEL:
    r = t/tb; L = math.log(r)/LN15
    d = 100.0*tb/(LN15*(1+L)**2*t*t)/12.0
    vals.append((d*(t-tb), i, n, d, t-tb))
lo = min(v for v, *_ in vals)
for v, i, n, d, c in sorted(vals, reverse=True):
    print(f"{i:>3} {n:>4} {d:>10.5f} {c:>8.2f} {v:>16.4f} {v/lo:>11.2f}x")
print("\n=> 若杠杆按『超额的比例』生效（例如每扫程成本降低 20%）：n=64/50 四格回报最高（1.2~1.4x）")
print("=> 若杠杆按『绝对时间』生效（例如核数地板）：n=15/16 四格回报最高（约 1.8~2.6x，见 S7）")

print("\n" + "="*128)
print("S16  地板的可辨识性审计：F 与形状 k 只有 1 个约束（两簇），任何 F∈[0,11.84] 都可配平")
print("="*128)
t16 = 51.71; t50 = 153.365; t64 = 191.97     # our t, cluster means
print(f"{'F(地板)':>9} {'k(幂次解出)':>12} {'pred(50)':>10} {'err%':>8}   verdict")
for F in [0.0, 2.72, 5.0, 8.0, 9.20, 11.84]:
    A16 = t16 - F; A64 = t64 - F
    k = math.log(A64/A16)/math.log(4.0)
    A = A16/16**k
    p50 = F + A*50**k
    print(f"{F:>9.2f} {k:>12.4f} {p50:>10.3f} {(p50-t50)/t50*100:>7.1f}%   {'admissible' if abs(p50-t50)/t50 < 0.04 else 'rejected'}")
print("\n=> 全区间 admissible => 「地板 F」在 n-标度上不可辨识。官方 A2 空 kernel 曲线(11.84)与")
print("   「F=0 + 幂次 0.95」在同样 2 参数下都能拟合。唯一能判决的是直接测量（或一次同形状 blockDim 对照）。")
print("\n可辨识的只有『超额 c 的等效指数』：")
for nm, ratio, nn in (("均值配对", 46.598/19.737, 57.0/15.5), ("取小配对", 42.085/19.190, 57.0/15.5),
                      ("取大配对", 51.110/20.285, 57.0/15.5)):
    print(f"  {nm:<8} c 比值 {ratio:.3f} over n 比值 {nn:.3f} -> γ = {math.log(ratio)/math.log(nn):.3f}")
print("  参考: 常数=0.000  n^0.5=0.500  n^1=1.000  n^2=2.000  n^3=3.000")
