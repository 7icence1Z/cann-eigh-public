# -*- coding: utf-8 -*-
"""W571y TBEST-FLOOR part 2: sweep-count model, floor decomposition, score scenarios."""
import math
LN15 = math.log(1.5)

def cs(r):
    return 100.0 / (1.0 + math.log(r)/LN15)

CELLS = [
    (1, 16, 30.83, 51.01), (2, 64, 145.95, 185.05), (3, 256, 1046.13, 192802.72),
    (4, 15, 29.70, 48.57), (5, 50, 108.08, 153.15), (6, 200, 752.51, 12499.16),
    (7, 16, 30.71, 52.41), (8, 64, 141.95, 198.89), (9, 256, 1047.99, 188021.82),
    (10, 15, 29.74, 47.94), (11, 50, 108.30, 153.58), (12, 200, 757.99, 12926.98),
]
SMALL_I = [0, 1, 3, 4, 6, 7, 9, 10]

print("="*100)
print("S5  「扫程数」结构模型 t = F + S*(n-2)   [由 kernel :3902 for(k=0;k+2<n;++k) 的迭代数给出]")
print("="*100)
grp = {}
for i, n, tb, t in CELLS:
    if n <= 64:
        grp.setdefault(n, []).append((tb, t))
for n in sorted(grp):
    tbs = [x[0] for x in grp[n]]; ts = [x[1] for x in grp[n]]
    print(f"n={n:>3}  sweeps(n-2)={n-2:>3}  tbest_mean={sum(tbs)/2:8.3f}  t_mean={sum(ts)/2:8.3f}")

def solve2(n1, y1, n2, y2):
    S = (y2-y1)/((n2-2)-(n1-2)); F = y1 - S*(n1-2)
    return F, S

for name, k in (("t_ours", 1), ("tbest", 0)):
    pts = {}
    for i, n, tb, t in CELLS:
        if n <= 64:
            pts.setdefault(n, []).append(tb if k == 0 else t)
    m = {n: sum(v)/len(v) for n, v in pts.items()}
    F, S = solve2(16, m[16], 64, m[64])
    print(f"\n{name}: 用 (n=16, n=64) 解 F,S -> F={F:8.3f}  S={S:8.4f}")
    print(f"{'n':>4} {'pred':>10} {'actual':>10} {'err%':>8}")
    for n in sorted(m):
        p = F + S*(n-2)
        print(f"{n:>4} {p:>10.3f} {m[n]:>10.3f} {(p-m[n])/m[n]*100:>7.1f}%")
    # least squares over 4 points
    xs = [(n-2) for n in sorted(m)]; ys = [m[n] for n in sorted(m)]
    mx = sum(xs)/4; my = sum(ys)/4
    S2 = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs)
    F2 = my - S2*mx
    print(f"   最小二乘 4 点: F={F2:8.3f} S={S2:8.4f}   max|err|={max(abs(F2+S2*x-y)/y for x,y in zip(xs,ys))*100:.1f}%")

print("\n" + "="*100)
print("S6  c(n) 的两项分解：c(n) = ΔF + ΔS*(n-2)。ΔF = 每次 launch 地板差，ΔS = 每扫程差")
print("="*100)
cm = {}
for i, n, tb, t in CELLS:
    if n <= 64:
        cm.setdefault(n, []).append(t-tb)
cmean = {n: sum(v)/len(v) for n, v in cm.items()}
Fc, Sc = solve2(16, cmean[16], 64, cmean[64])
print(f"由 (n=16,n=64) 解: ΔF={Fc:.3f}  ΔS={Sc:.4f}  (每扫程差)")
print(f"{'n':>4} {'sweeps':>7} {'pred c':>9} {'actual c':>9} {'err%':>8} {'actual pair':>28}")
for n in sorted(cm):
    p = Fc + Sc*(n-2)
    print(f"{n:>4} {n-2:>7} {p:>9.3f} {cmean[n]:>9.3f} {(p-cmean[n])/cmean[n]*100:>7.1f}%   {[round(v,2) for v in cm[n]]}")
print(f"\n=> n=16 的 c 分解: 地板项 {Fc:.2f} + 扫程项 {Sc*14:.2f} = {Fc+Sc*14:.2f}  (实测 {cmean[16]:.2f})")
print(f"=> 地板项占比 {Fc/(Fc+Sc*14)*100:.0f}%")
print(f"=> 每扫程差 {Sc:.4f} 相对我方每扫程 {solve2(16, cmean[16]+ (0), 64, cmean[64])}:")
pts = {}
for i, n, tb, t in CELLS:
    if n <= 64:
        pts.setdefault(n, []).append(t)
mt = {n: sum(v)/len(v) for n, v in pts.items()}
Fo, So = solve2(16, mt[16], 64, mt[64])
print(f"   我方 t = {Fo:.3f} + {So:.4f}*(n-2) ;  tbest S 见上 ;  ΔS/So = {Sc/So*100:.1f}%")
print(f"   => 每扫程差 {Sc:.3f} 若全部来自 28 次 V_S/S_V 排空，则每次排空 = {Sc/2:.4f} 榜面单位")
print(f"      (已记录的 SyncAll/flag 单价带 0.023~0.092 榜面单位/次 -> 差 {Sc/2/0.092:.1f}~{Sc/2/0.023:.1f} 倍)")

print("\n" + "="*100)
print("S7  每单位「绝对时间削减」的边际分（不是 d/dln r）")
print("="*100)
print(f"{'i':>3} {'n':>4} {'r':>8} {'L':>7} {'dcs/dt':>9} {'dscore/dt':>10} {'每砍 1 单位得':>12}")
rows = []
for i, n, tb, t in CELLS:
    if n > 64: continue
    r = t/tb; L = math.log(r)/LN15
    d = 100.0*tb/(LN15*(1+L)**2*t*t)   # dcs/dt
    rows.append((d/12.0, i, n, r, L, d))
for v, i, n, r, L, d in sorted(rows, reverse=True):
    print(f"{i:>3} {n:>4} {r:>8.4f} {L:>7.4f} {d:>9.4f} {d/12:>10.5f} {v:>12.5f}")
print("=> 按「每砍 1 榜面时间单位」排序：n=15/16 最高，n=64(c8) 最低；与按 d/dln r 排序（n=64 最高）相反")
print("   原因：d/dln r 已把「相对提速」归一化，而工程上可砍的绝对量受 t 本身限制")

print("\n" + "="*100)
print("S8  分数情景")
print("="*100)
base_r = [t/tb for i, n, tb, t in sorted(CELLS)]
print(f"现状 score = {sum(cs(r) for r in base_r)/12:.4f}")

def scen(name, override):
    rr = list(base_r)
    for idx, val in override.items():
        rr[idx] = val
    s = sum(cs(x) for x in rr)/12
    print(f"{name:<52} {s:>9.4f}  Δ={s - sum(cs(x) for x in base_r)/12:+.4f}")

scen("现状（rank4, 36.97）", {})
scen("八小格全到 r=1.2", {i: 1.2 for i in SMALL_I})
scen("八小格全到 r=1.4", {i: 1.4 for i in SMALL_I})
scen("仅 n=50/64 四格到 r=1.2", {1: 1.2, 4: 1.2, 7: 1.2, 10: 1.2})
scen("仅 n=15/16 四格到 r=1.2", {0: 1.2, 3: 1.2, 6: 1.2, 9: 1.2})
R1 = [1.1126, 1.0066, 1.3747, 1.0973, 1.0, 1.0759, 1.1276, 1.0098, 1.374, 1.0921, 1.0, 1.0641]
R2 = [1.0331, 1.2626, 1.0, 1.0306, 1.357, 1.0546, 1.0287, 1.31, 1.0, 1.0225, 1.3318, 1.0338]
best_vis = {i: min(R1[i], R2[i]) for i in SMALL_I}
scen("八小格 = 可见前沿 min(rank1,rank2)", best_vis)
scen("八小格 = rank1 的 r", {i: R1[i] for i in SMALL_I})
scen("八小格 = rank1 且 四大格 = rank1", {i: R1[i] for i in range(12)})
scen("12 格全 r=1.2（理论上界）", {i: 1.2 for i in range(12)})

print("\n" + "="*100)
print("S9  「已识别杠杆」叠加后能到哪：blockDim 地板差 × 三种尺子 + 扫程差（模型）")
print("="*100)
RULERS = {"官方A2 Mix (p20 11.84 - p1 2.72)": 9.12, "第三方空body (0.04/核)": 0.80, "本仓价格模型截距": 6.0}
bat = {15: 1, 16: 1, 50: 3, 64: 4}
tgt = {i: 1.2*tb for i, n, tb, t in CELLS}
print(f"{'i':>3} {'n':>4} {'t':>9} {'目标@1.2':>9}", end="")
for nm in RULERS: print(f" {'L1='+nm[:14]:>18}", end="")
print(f" {'+L2扫程差':>10}  {'判决':>10}")
for i, n, tb, t in CELLS:
    if n > 64: continue
    print(f"{i:>3} {n:>4} {t:>9.2f} {tgt[i]:>9.2f}", end="")
    for nm, dv in RULERS.items():
        v = t - dv
        print(f" {v:>11.2f}{'(OK)' if v <= tgt[i] else '(x)':>7}", end="")
    v2 = t - RULERS["官方A2 Mix (p20 11.84 - p1 2.72)"] - Sc*(n-2)
    print(f" {v2:>10.2f}  {'OK' if v2 <= tgt[i] else 'SHORT':>10}")
print("\n(L2 = 把每扫程差 ΔS 压到 0，即 tbest 的每扫程单价；这是 [模型]，ΔS 从 S6 拟合来)")
