# -*- coding: utf-8 -*-
"""W571y TBEST-FLOOR part 3: identifiability discipline + effective exponent + stack scores."""
import math
LN15 = math.log(1.5)
def cs(r): return 100.0/(1.0+math.log(r)/LN15)

CELLS = [
    (1, 16, 30.83, 51.01), (2, 64, 145.95, 185.05), (3, 256, 1046.13, 192802.72),
    (4, 15, 29.70, 48.57), (5, 50, 108.08, 153.15), (6, 200, 752.51, 12499.16),
    (7, 16, 30.71, 52.41), (8, 64, 141.95, 198.89), (9, 256, 1047.99, 188021.82),
    (10, 15, 29.74, 47.94), (11, 50, 108.30, 153.58), (12, 200, 757.99, 12926.98),
]
SMALL_I = [0, 1, 3, 4, 6, 7, 9, 10]
base = sum(cs(t/tb) for i, n, tb, t in sorted(CELLS))/12

print("="*100)
print("S10 自由度审计：(n-2)/n 等任何趋势律的『不可辨识』证明")
print("="*100)
print("""8 个小格只有 4 个 n 值 = {15,16,50,64}，且聚成两簇 {13,14} 与 {48,62}（按 n-2 扫程）。
   => 关于「n 趋势」的净自由度 = 1（两簇均值之比），任何两参数族都精确穿过两簇、外推为零信息。""")
print("\n簇均值：")
c1c = [t-tb for i, n, tb, t in CELLS if n <= 16]
c2c = [t-tb for i, n, tb, t in CELLS if 50 <= n <= 64]
print(f"  簇1 n∈{{15,16}}  c = {[round(t-tb,2) for i,n,tb,t in CELLS if n<=16]}  mean={sum(c1c)/4:.3f}")
print(f"  簇2 n∈{{50,64}}  c = {[round(t-tb,2) for i,n,tb,t in CELLS if 50<=n<=64]}  mean={sum(c2c)/4:.3f}")

print("\n" + "="*100)
print("S11  唯一可辨识的量：等效指数 γ，c ∝ n^γ。三种配对方式给出 γ 的区间")
print("="*100)
g1 = [t-tb for i, n, tb, t in CELLS if n == 15]; g2 = [t-tb for i, n, tb, t in CELLS if n == 16]
h1 = [t-tb for i, n, tb, t in CELLS if n == 50]; h2 = [t-tb for i, n, tb, t in CELLS if n == 64]
n1, n2 = 15.5, 57.0   # cluster centroids (2 cells each at 15/16 -> 15.5 ; 50/64 -> 57)
print(f"{'配对方式':<22} {'c(簇1)':>9} {'c(簇2)':>9} {'比值':>8} {'γ':>8}")
for nm, a, b, na, nb in (
    ("均值(全部)",     sum(g1+g2)/4, sum(h1+h2)/4, 15.5, 57.0),
    ("最小(两格取小)", min(g1[0], g2[0]) if False else (min(g1)+min(g2))/2, (min(h1)+min(h2))/2, 15.5, 57.0),
    ("最大(两格取大)", (max(g1)+max(g2))/2, (max(h1)+max(h2))/2, 15.5, 57.0),
    ("15 vs 50 直配", g1[0], h1[0], 15.0, 50.0),
    ("16 vs 64 直配", g2[0], h2[0], 16.0, 64.0),
):
    ratio = b/a; gam = math.log(ratio)/math.log(nb/na)
    print(f"{nm:<22} {a:>9.3f} {b:>9.3f} {ratio:>8.3f} {gam:>8.3f}")
print("\n候选律在同一区间应给出的比值：")
for k, lab in ((0.0, "常数"), (0.5, "n^0.5"), (1.0, "n^1"), (2.0, "n^2"), (3.0, "n^3")):
    print(f"  {lab:<8} 比值 = {(57.0/15.5)**k:>8.3f}   (15->50: {(50/15)**k:>7.3f}, 16->64: {(64/16)**k:>7.3f})")

print("\n" + "="*100)
print("S12  逐格「需提速 ×」 vs 「可见队已证明的提速 ×」——可达性硬证据")
print("="*100)
R1 = [1.1126, 1.0066, 1.3747, 1.0973, 1.0, 1.0759, 1.1276, 1.0098, 1.374, 1.0921, 1.0, 1.0641]
R2 = [1.0331, 1.2626, 1.0, 1.0306, 1.357, 1.0546, 1.0287, 1.31, 1.0, 1.0225, 1.3318, 1.0338]
print(f"{'i':>3} {'n':>4} {'r_ours':>8} {'需提速':>7} {'rank1提速':>10} {'rank2提速':>10} {'最小余量':>9}")
worst = 9
for idx, (i, n, tb, t) in enumerate(CELLS):
    need = t/(1.2*tb)
    d1 = t/(R1[idx]*tb); d2 = t/(R2[idx]*tb)
    m = max(d1, d2)/need
    if i in [x+1 for x in SMALL_I]: worst = min(worst, m)
    print(f"{i:>3} {n:>4} {t/tb:>8.4f} {need:>7.3f} {d1:>10.3f} {d2:>10.3f} {m:>9.3f}")
print(f"\n=> 八小格里，『可见队已证明的最大提速 / 我们需要的最少提速』最小者 = {worst:.3f} (>1 即可达)")
print("   => 八小格全部：可见前沿比我们的 r=1.2 目标至少再快 %.0f%%" % ((worst-1)*100))

print("\n" + "="*100)
print("S13  分数情景（续）：cap-at-1.4 / 杠杆叠加的兑现率敏感性")
print("="*100)
def scen(name, override):
    rr = [t/tb for i, n, tb, t in sorted(CELLS)]
    for k, v in override.items(): rr[k] = v
    s = sum(cs(x) for x in rr)/12
    print(f"{name:<56} {s:>9.4f}  Δ={s-base:+.4f}")
    return s

cur = [t/tb for i, n, tb, t in sorted(CELLS)]
scen("现状", {})
scen("八小格 cap: r -> min(r,1.4)", {i: min(cur[i], 1.4) for i in SMALL_I})
scen("八小格 cap: r -> min(r,1.3)", {i: min(cur[i], 1.3) for i in SMALL_I})
scen("八小格全到 r=1.2", {i: 1.2 for i in SMALL_I})
scen("八小格 = 可见前沿 min(rank1,rank2)", {i: min(R1[i], R2[i]) for i in SMALL_I})

print("\n--- 杠杆叠加：L1(blockDim 地板差) × 兑现率 + L2(每扫程差 ΔS=0.564 × (n-2)) × 兑现率 ---")
dF, dS = 13.042, 0.5642
for f_fl, f_sw in ((1.0, 1.0), (1.0, 0.5), (0.75, 0.5), (0.5, 0.5), (0.5, 0.0), (1.0, 0.0)):
    rr = list(cur)
    for i in SMALL_I:
        n = [c[1] for c in sorted(CELLS)][i]
        tb, t = [c[2] for c in sorted(CELLS)][i], [c[3] for c in sorted(CELLS)][i]
        t2 = t - f_fl*dF - f_sw*dS*(n-2)
        rr[i] = max(t2, tb)/tb
    s = sum(cs(x) for x in rr)/12
    ok = sum(1 for i in SMALL_I if rr[i] <= 1.2)
    print(f"  地板兑现{f_fl:>4.0%} 扫程兑现{f_sw:>4.0%} : score={s:>8.4f} Δ={s-base:+7.4f}  八小格达 r≤1.2 的格数={ok}/8")
