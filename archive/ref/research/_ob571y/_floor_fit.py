# -*- coding: utf-8 -*-
"""W571y TBEST-FLOOR : c(n) power-law identification tests + r=1.2 reachability.
Pure stdout. No writes outside ref\research\.
Units: 榜面原始时间单位 (never ms/us/ns).
"""
import math, itertools

LN15 = math.log(1.5)

# ---- cell table (from _score_board_now.json, 2026-11-04T04:32) ----
# i, n, batch, path, tbest, t
CELLS = [
    (1, 16, 1, "aLine:3816fast", 30.83, 51.01),
    (2, 64, 4, "aLine:3816fast", 145.95, 185.05),
    (3, 256, 4, "GM 4core", 1046.13, 192802.72),
    (4, 15, 1, "aLine:3822row", 29.70, 48.57),
    (5, 50, 3, "aLine:3822row", 108.08, 153.15),
    (6, 200, None, "n2Ub 40core", 752.51, 12499.16),
    (7, 16, 1, "aLine:3816fast", 30.71, 52.41),
    (8, 64, 4, "aLine:3816fast", 141.95, 198.89),
    (9, 256, 4, "GM 4core", 1047.99, 188021.82),
    (10, 15, 1, "aLine:3822row", 29.74, 47.94),
    (11, 50, 3, "aLine:3822row", 108.30, 153.58),
    (12, 200, None, "n2Ub 40core", 757.99, 12926.98),
]
SMALL = [c for c in CELLS if c[1] <= 64]

def cs(r):
    return 100.0 / (1.0 + math.log(r) / LN15)

print("="*100)
print("S0  per-cell excess c = t - tbest   (SMALL cells only, n<=64)")
print("="*100)
print(f"{'i':>3} {'n':>4} {'tbest':>9} {'t':>10} {'c':>9} {'r':>8} {'c/t':>7} {'path':>16}")
for i, n, b, p, tb, t in SMALL:
    print(f"{i:>3} {n:>4} {tb:>9.2f} {t:>10.2f} {t-tb:>9.3f} {t/tb:>8.4f} {(t-tb)/t:>7.3f} {p:>16}")

byn = {}
for i, n, b, p, tb, t in SMALL:
    byn.setdefault(n, []).append((i, tb, t, t - tb))
print("\n--- grouped by n ---")
means = {}
for n in sorted(byn):
    tb = [x[1] for x in byn[n]]; t = [x[2] for x in byn[n]]; c = [x[3] for x in byn[n]]
    means[n] = (sum(tb)/len(tb), sum(t)/len(t), sum(c)/len(c), (max(tb)+min(tb))/2, (max(t)+min(t))/2)
    print(f"n={n:>4}  cells={len(byn[n])}  tbest={tb}  t={t}  c={[round(x,3) for x in c]}"
          f"  | c mean={sum(c)/len(c):7.3f}  c range=[{min(c):.2f},{max(c):.2f}]"
          f"  spread={(max(c)-min(c))/ (sum(c)/len(c))*100:5.1f}%")

print("\n" + "="*100)
print("S1  c(n) 幂次可辨识性：三档均值只有 3 个点；两参数族(a+b*n^k)必然可调 -> 判据只能用 LOO")
print("="*100)
xs = sorted(means)
cm = [means[n][2] for n in xs]
print("points (n, c_mean):", [(n, round(means[n][2], 3)) for n in xs])

def fit_power(xs, ys, k):
    """least squares for y = a + b * x^k, returns (a,b,sse)"""
    f = [x**k for x in xs]
    m = len(xs)
    sf = sum(f); sff = sum(v*v for v in f); sy = sum(ys); sfy = sum(fi*yi for fi, yi in zip(f, ys))
    den = m*sff - sf*sf
    if abs(den) < 1e-15:
        return None
    b = (m*sfy - sf*sy)/den
    a = (sy - b*sf)/m
    sse = sum((a + b*fi - yi)**2 for fi, yi in zip(f, ys))
    return a, b, sse

print(f"\n{'k':>6} {'a(截距)':>12} {'b':>14} {'SSE':>12} {'max|res|':>10}   predict-note")
for k in [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]:
    r = fit_power(xs, cm, k)
    if r is None: continue
    a, b, sse = r
    res = [abs(a + b*x**k - y) for x, y in zip(xs, cm)]
    print(f"{k:>6.2f} {a:>12.4f} {b:>14.6f} {sse:>12.4f} {max(res):>10.4f}")

# 2-point solve for each k using (16,64) then predict 50  -> the only honest test
print("\n--- 角点检验：用 n=16 与 n=64 解 (a,b)，预测 n=50 ---")
a16, c16 = 16.0, means[16][2]
a64, c64 = 64.0, means[64][2]
a50, c50 = 50.0, means[50][2]
print(f"{'k':>6} {'a':>11} {'b':>13} {'pred(50)':>10} {'actual(50)':>11} {'err%':>8}")
for k in [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
    f16, f64, f50 = a16**k, a64**k, a50**k
    if abs(f64 - f16) < 1e-15:  # k=0 constant model
        pred = c16; bb = 0.0; aa = c16
    else:
        bb = (c64 - c16)/(f64 - f16); aa = c16 - bb*f16
        pred = aa + bb*f50
    print(f"{k:>6.2f} {aa:>11.3f} {bb:>13.6f} {pred:>10.3f} {c50:>11.3f} {(pred-c50)/c50*100:>7.1f}%")

print("\n--- 同法做 tbest(n) 与 t(n) 各自的 (F, 幂次) 可辨识带 ---")
for name, idx in (("tbest", 1), ("t_ours", 2)):
    ys = [means[n][idx] for n in xs]
    print(f"\n{name}: points={[(n, round(y,3)) for n,y in zip(xs,ys)]}")
    print(f"{'k':>6} {'F(截距)':>11} {'slope':>13} {'pred(50)':>10} {'err%':>8}   {'F作为地板的下界':>14}")
    for k in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]:
        f16, f64, f50 = a16**k, a64**k, a50**k
        bb = (ys[1] - ys[0])/(f64 - f16); aa = ys[0] - bb*f16
        pred = aa + bb*f50
        print(f"{k:>6.2f} {aa:>11.3f} {bb:>13.6f} {pred:>10.3f} {(pred-ys[2])/ys[2]*100:>7.1f}%")

print("\n" + "="*100)
print("S2  非参数判决：只靠区间重叠，不假设任何幂次")
print("="*100)
iv = {n: (min(x[3] for x in byn[n]), max(x[3] for x in byn[n])) for n in byn}
for n in sorted(iv):
    print(f"n={n:>4}  c in [{iv[n][0]:.3f}, {iv[n][1]:.3f}]  width={(iv[n][1]-iv[n][0]):.3f}")
print(f"\n台阶比 c(50)/c(16) = {means[50][2]/means[16][2]:.3f}  (n^3 比 = {(50/16)**3:.2f}, n^2 = {(50/16)**2:.2f}, n = {50/16:.2f})")
print(f"c(50) 落在 c(64) 的区间内? {iv[64][0] <= means[50][2] <= iv[64][1]}"
      f"   -> 50->64 无可辨识增长（n^3 涨 {(64/50)**3:.2f}x, n^2 涨 {(64/50)**2:.2f}x, n 涨 {64/50:.2f}x）")

print("\n" + "="*100)
print("S3  tbest 与 t 的 (F, k) 反解：r=1.2 对「共享地板 F」的敏感性")
print("="*100)
Tb, To = 30.83, 51.01   # c1
print(f"锚点 c1: tbest={Tb}  t_ours={To}  target(1.2x)={1.2*Tb:.3f}")
print(f"{'F(共享地板)':>12} {'w_best':>9} {'w_ours':>9} {'需要 w_ours<=':>13} {'需砍比例':>9} {'计算部分需提速':>12}")
for F in [0.0, 2.72, 4.16, 5.96, 7.42, 9.20, 11.84, 20.0, 24.0]:
    wb = Tb - F; wo = To - F
    need = 1.2*Tb - F
    print(f"{F:>12.2f} {wb:>9.3f} {wo:>9.3f} {need:>13.3f} {(wo-need)/wo*100:>8.1f}% {wo/need:>12.3f}x")
print("\n=> 地板越大，需要砍的计算部分比例越高（因为固定的绝对目标 1.2*tbest 只能从计算部分出）")

print("\n" + "="*100)
print("S4  可见前沿：rank1/rank2 每格 t，以及「已证明可达」相对「r=1.2 目标」的余量")
print("="*100)
R1 = [1.1126, 1.0066, 1.3747, 1.0973, 1.0, 1.0759, 1.1276, 1.0098, 1.374, 1.0921, 1.0, 1.0641]
R2 = [1.0331, 1.2626, 1.0, 1.0306, 1.357, 1.0546, 1.0287, 1.31, 1.0, 1.0225, 1.3318, 1.0338]
hdr = f"{'i':>3} {'n':>4} {'tbest':>9} {'t_ours':>10} {'r_ours':>8} {'r@1.2':>9} {'需提速':>7}"
hdr += f" {'t(rank1)':>10} {'t(rank2)':>10} {'best_vis':>10} {'已证提速':>8} {'余量':>6}"
print(hdr)
for idx, (i, n, b, p, tb, t) in enumerate(CELLS):
    tgt = 1.2*tb
    need = t/tgt
    t1 = R1[idx]*tb; t2 = R2[idx]*tb
    bv = min(t1, t2)
    demon = t/bv
    print(f"{i:>3} {n:>4} {tb:>9.2f} {t:>10.2f} {t/tb:>8.4f} {tgt:>9.2f} {need:>7.3f}"
          f" {t1:>10.2f} {t2:>10.2f} {bv:>10.2f} {demon:>8.3f} {demon/need:>6.3f}")
