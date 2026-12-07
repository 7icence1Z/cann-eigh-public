# -*- coding: utf-8 -*-
"""W571y_SMALLN_AUDIT 的分数/预算计算器（只读输入，纯算术，不碰 kernel）。

score = mean_12[ 100 / (1 + ln(t/tbest)/ln 1.5) ],  tbest = 全局最小（含我方自己）
"""
from math import log
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

L15 = log(1.5)

# (label, tbest, ours)  —— 一手榜面数据（父 agent 提供，score 36.4631）
CELLS = [
    ("n=16 #1",  30.90,  52.85),
    ("n=16 #2",  31.10,  53.99),
    ("n=15 #1",  29.86,  49.94),
    ("n=15 #2",  29.87,  49.42),
    ("n=50 #1", 108.88, 155.27),
    ("n=50 #2", 108.59, 155.39),
    ("n=64 #1", 147.80, 188.31),
    ("n=64 #2", 143.82, 201.61),
    ("n=200 #1", 782.32, 12147.0),
    ("n=200 #2", 782.80, 13113.0),
    ("n=256 #1", 1047.28, 193045.0),
    ("n=256 #2", 1049.13, 190048.0),
]


def s(t, tbest):
    r = tbest / t
    if r > 1.0:
        r = 1.0
    return 100.0 / (1.0 + log(1.0 / r) / L15)


def total(times):
    return sum(s(times[i], CELLS[i][1]) for i in range(12)) / 12.0


def show(times, tag):
    sc = total(times)
    print("%-46s score=%8.4f  (%+7.4f)" % (tag, sc, sc - base))
    return sc


base = total([o for (_, _, o) in CELLS])
print("=== 0. 基线复算 ===")
for (lab, tb, o) in CELLS:
    print("  %-9s tbest=%9.2f ours=%9.2f  ratio=%.5f  cell=%7.3f" % (lab, tb, o, tb / o, s(o, tb)))
print("  12 格均值 = %.4f   （父 agent 给的一手值 36.4631，差 %+.4f）" % (base, base - 36.4631))
print("  距晋级线 +8.0569 的阈值 = %.4f" % (base + 8.0569))

ours = [o for (_, _, o) in CELLS]


def with_override(idx_val):
    t = list(ours)
    for i, v in idx_val.items():
        t[i] = v
    return t


print()
print("=== 1. 单形状打到 tbest（ratio=1.0）的收益 ===")
for name, idxs in [
    ("n=16 两格", [0, 1]),
    ("n=15 两格", [2, 3]),
    ("n=50 两格", [4, 5]),
    ("n=64 两格", [6, 7]),
    ("n=200 两格", [8, 9]),
    ("n=256 两格", [10, 11]),
]:
    ov = {i: CELLS[i][1] for i in idxs}
    show(with_override(ov), "只把 %s 打到 tbest" % name)

print()
print("=== 2. 四小格（n<=64）均匀加速 f 倍 ===")
for f in (1.05, 1.10, 1.15, 1.20, 1.25, 1.30):
    ov = {i: min(ours[i], CELLS[i][1] * f) if ours[i] > CELLS[i][1] else ours[i] for i in range(8)}
    # f=1.2 表示我方时间 /= 1.2
    ov = {i: max(CELLS[i][1], ours[i] / f) for i in range(8)}
    show(with_override(ov), "四小格均匀快 %.2fx" % f)
    if f == 1.20:
        print("      （父 agent 的表：f=1.2 => 46.31）")

print()
print("=== 3. 具体单点改动（Audit 的候选清单，逐个算分）===")
cands = [
    # (标签, {cell_idx: new_time})
    ("W1 只 n=16（−4.48）", {0: 52.85 - 4.48, 1: 53.99 - 4.48}),
    ("W1 只 n=64（−17.9）", {6: 188.31 - 17.9, 7: 201.61 - 17.9}),
    ("W1 只 n=50（−14.0）", {4: 155.27 - 14.0, 5: 155.39 - 14.0}),
    ("W1 只 n=15（−4.2）", {2: 49.94 - 4.2, 3: 49.42 - 4.2}),
    ("W1 四小格全落（一次改动，一个代码点）", {0: 52.85 - 4.48, 1: 53.99 - 4.48,
                                              2: 49.94 - 4.2, 3: 49.42 - 4.2,
                                              4: 155.27 - 14.0, 5: 155.39 - 14.0,
                                              6: 188.31 - 17.9, 7: 201.61 - 17.9}),
    ("W1 四小格全落 + 半价兑现（×0.5）", {0: 52.85 - 2.24, 1: 53.99 - 2.24,
                                         2: 49.94 - 2.1, 3: 49.42 - 2.1,
                                         4: 155.27 - 7.0, 5: 155.39 - 7.0,
                                         6: 188.31 - 8.95, 7: 201.61 - 8.95}),
    ("W2 假设 λ 相免费（n=16 −15.5 µs，不可达上界）", {0: 52.85 - 15.5, 1: 53.99 - 15.5}),
    ("W2' 同上 + W1", {0: 52.85 - 20.0, 1: 53.99 - 20.0}),
    ("W3+W4+W5+W6 全清（n=16 −8.9 µs，可动项全拿）", {0: 52.85 - 8.9, 1: 53.99 - 8.9}),
    ("n=50 Sturm 轮数 17→15（λ −9.7 µs）", {4: 155.27 - 9.7, 5: 155.39 - 9.7}),
    ("n=50 λ 相砍半（17→8 轮，精度不允许）", {4: 155.27 - 32.5, 5: 155.39 - 32.5}),
    ("n=64 λ 相砍半（精度不允许）", {6: 188.31 - 43.8, 7: 201.61 - 43.8}),
    ("n=200 加速 2x", {8: 12147.0 / 2, 9: 13113.0 / 2}),
    ("n=256 加速 2x", {10: 193045.0 / 2, 11: 190048.0 / 2}),
]
rows = []
for lab, ov in cands:
    sc = total(with_override(ov))
    rows.append((sc - base, lab, sc))
for d, lab, sc in sorted(rows, reverse=True):
    print("  %+7.4f  %-52s score=%8.4f" % (d, lab, sc))

print()
print("=== 5. 边际价值：每快 1% 值多少分（由公式解析求导）===")
print("   ds/d(ln t) = 100/L /(1+x)^2, x = ln(1/r)/L  ⇒  每 1% ⇒ 2.466/(1+x)^2")
for i, (lab, tb, o) in enumerate(CELLS):
    x = log(o / tb) / L15
    print("  %-9s x=%6.3f  每 1%% = %+.4f 分   （12 格均摊后 %+.4f）"
          % (lab, x, 2.466 / (1 + x) ** 2, 2.466 / (1 + x) ** 2 / 12.0))

print()
print("=== 6. 各组要多快才够 +8.0569（阈值 %.4f）===" % (base + 8.0569))


def need(group, target=base + 8.0569):
    lo, hi = 1.0, 4.0
    for _ in range(80):
        f = (lo + hi) / 2
        ov = {i: max(CELLS[i][1], ours[i] / f) for i in group}
        if total(with_override(ov)) >= target:
            hi = f
        else:
            lo = f
    ov = {i: max(CELLS[i][1], ours[i] / hi) for i in group}
    tt = with_override(ov)
    return hi, total(tt), ["%.2f" % tt[i] for i in group]


for nm, g in [
    ("n=16 两格", [0, 1]), ("n=15 两格", [2, 3]), ("n=50 两格", [4, 5]),
    ("n=64 两格", [6, 7]), ("n=50+n=64 四格", [4, 5, 6, 7]),
    ("四小格 n<=64", list(range(8))), ("n=16+n=15", [0, 1, 2, 3]),
    ("n=200 两格", [8, 9]), ("n=256 两格", [10, 11]),
]:
    f, sc, ts = need(g)
    flag = "" if f < 3.99 else "  ← 4x 以内做不到"
    print("  %-14s 需 ×%.3f  ⇒ score=%.4f  时间 %s%s" % (nm, f, sc, ts, flag))
NS = 17.7e-3  # µs / 条（全依赖向量语句）
T = 52.85
NEED = T - 30.90
print("  n=16：52.85 -> 30.90 需砍 %.2f µs（%.1f%%），即 ×%.3f" % (NEED, 100 * NEED / T, T / 30.90))
print("  换算成全依赖向量语句 = %.2f µs / %.3f µs = %.0f 条" % (NEED, NS, NEED / NS))
print("  而 pkg_vT 在 n=16 实际执行的向量语句 ≈ 830 条（_fnprof 853）")
print("  ⇒ 要砍掉的语句数 / 实有语句数 = %.2f 倍 ⇒ 算术上不可能" % (NEED / NS / 853.0))
print("  floor+seg1+seg5 = 5.8+18.2+7.7 = %.1f µs  >  30.90 µs（λ/invit/seg6/DMA 全免费也打不过）"
      % (5.8 + 18.2 + 7.7))
