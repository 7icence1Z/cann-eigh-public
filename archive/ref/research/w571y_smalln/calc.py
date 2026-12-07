# -*- coding: utf-8 -*-
"""W571y SMALLN 取证：榜面分数模型、blockDim 三情形、④ 归因、⑦ 路线图。
只写 ref/research/w571y_smalln/ 。运行： py -3 calc.py
"""
import math

LN15 = math.log(1.5)


def cs(t, tbest):
    """格分 = 100 / (1 + L), L = ln(r)/ln(1.5), r = t/tbest。"""
    r = t / tbest
    L = math.log(r) / LN15
    return 100.0 / (1.0 + L), r


def need_cs():
    return 100.0 / (1.0 + math.log(1.2) / LN15)


def t_for_cs(target, tbest):
    L = 100.0 / target - 1.0
    return tbest * (1.5 ** L)


CELLS = [
    # name, n, tbest, t_now, add_const
    ("c10", 15, 29.74, 47.94, 19.03),
    ("c4",  15, 29.70, 48.57, 20.01),
    ("c1",  16, 30.83, 51.01, 21.04),
    ("c7",  16, 30.71, 52.41, 22.42),
]
STAGE_A = {"c10": 2.88, "c4": 2.84, "c1": 2.94, "c7": 3.03}

print("=" * 78)
print("B0  现状复核（r、格分、到 r=1.2 的缺口）")
print("=" * 78)
CS12 = need_cs()
print(f"  r=1.2 对应格分 = {CS12:.4f}")
svg = svg_tot = svd_tot = 0.0
for nm, n, tb, t, _ac in CELLS:
    c, r = cs(t, tb)
    d = CS12 - c
    svg += c
    svg_tot += d
    svd_tot += d
    print(f"  {nm:<4} n={n:<3} tbest={tb:<6} t={t:<6} r={r:.4f}  格分={c:.4f}  缺口={d:.4f}")
print(f"  四格格分合计 = {svg:.4f}   缺口合计 = {svg_tot:.4f}   ÷12 = {svg_tot/12:.4f} 总分")
print(f"  四格占总分 {svg:.2f}/443.59 = {svg/443.59*100:.2f}%")

print()
print("=" * 78)
print("B1  blockDim 三情形（自算，Δt = 9.12 / 4.56 / 0）")
print("=" * 78)
for tag, dt in (("乐观 Δt=9.12", 9.12), ("中性 Δt=4.56", 4.56), ("悲观 Δt=0.00", 0.0)):
    print(f"  --- {tag} ---")
    tot = 0.0
    for nm, n, tb, t, _ac in CELLS:
        t2 = t - dt
        c2, r2 = cs(t2, tb)
        c1v, r1 = cs(t, tb)
        tot += (c2 - c1v)
        print(f"    {nm:<4} t {t:6.2f} -> {t2:6.2f}   r {r1:.4f} -> {r2:.4f}"
              f"   格分 {c1v:.2f} -> {c2:.2f}  (+{c2-c1v:.3f})")
    print(f"    Σ四格 Δ = +{tot:.3f} 格面 = +{tot/12:.3f} 总分")

print()
print("=" * 78)
print("B2  ④ n=15 vs n=16 的算术核查")
print("=" * 78)
for nm, n, tb, t, _ac in CELLS:
    print(f"  {nm} n={n} t={t}  tbest={tb}  加性常数={_ac}")
g15 = [c for c in CELLS if c[1] == 15]
g16 = [c for c in CELLS if c[1] == 16]
print(f"  n=15 两格 t 均值 = {sum(c[3] for c in g15)/2:.4f}")
print(f"  n=16 两格 t 均值 = {sum(c[3] for c in g16)/2:.4f}")
print(f"  Δt(n16-n15) = {sum(c[3] for c in g16)/2 - sum(c[3] for c in g15)/2:.4f}")
print(f"  n=15 tbest 均值 = {sum(c[2] for c in g15)/2:.4f}")
print(f"  n=16 tbest 均值 = {sum(c[2] for c in g16)/2:.4f}")
print(f"  Δtbest = {sum(c[2] for c in g16)/2 - sum(c[2] for c in g15)/2:.4f}")
print(f"  c(15)=18.535 c(16)=20.940  Δc = {20.940-18.535:.4f}")

print()
print("=" * 78)
print("B3  ⑦ 路线图：Stage A 的 Δcs -> Δt，与 blockDim 合并")
print("=" * 78)
print(f"  {'cell':<5}{'cs0':>8}{'Δt_A':>8}{'t_A':>8}{'cs_A':>8}"
      f"{'Δt_bd9.12':>11}{'t_both':>8}{'cs_both':>9}{'缺到1.2':>9}")
sumA = sumBD = sumBoth = 0.0
rows = {}
for nm, n, tb, t, _ac in CELLS:
    c0, r0 = cs(t, tb)
    cA_goal = c0 + STAGE_A[nm]
    tA = t_for_cs(cA_goal, tb)
    dtA = t - tA
    tB = tA - 9.12
    cB, rB = cs(tB, tb)
    rows[nm] = dict(c0=c0, dtA=dtA, tA=tA, cA=cA_goal, tB=tB, cB=cB,
                    gap=CS12 - cB)
    sumA += cA_goal
    sumBoth += cB
    print(f"  {nm:<5}{c0:>8.2f}{dtA:>8.3f}{tA:>8.3f}{cA_goal:>8.2f}"
          f"{9.12:>11.2f}{tB:>8.3f}{cB:>9.2f}{CS12-cB:>9.2f}")
print(f"  Σ 四格：现状 {svg:.2f} | +StageA {sumA:.2f} | +StageA+blockDim(乐观) {sumBoth:.2f}"
      f" | 目标 {CS12*4:.2f}")
print(f"  缺口（格面）：{CS12*4 - sumBoth:.2f}")
print()
print("  --- 四种组合的 Σ四格 与 是否达 1.2 ---")
for tag, dtA_on, dtbd in (("StageA only", True, 0.0),
                          ("blockDim 乐观 only", False, 9.12),
                          ("blockDim 中性 only", False, 4.56),
                          ("StageA + blockDim 乐观", True, 9.12),
                          ("StageA + blockDim 中性", True, 4.56),
                          ("StageA + blockDim 悲观", True, 0.0)):
    s = 0.0
    over = []
    for nm, n, tb, t, _ac in CELLS:
        dtA = rows[nm]["dtA"] if dtA_on else 0.0
        c2, r2 = cs(t - dtA - dtbd, tb)
        s += c2
        if r2 <= 1.2:
            over.append(nm)
    print(f"    {tag:<26} Σ格分={s:8.3f}  Δ={s-svg:+7.3f} = {(s-svg)/12:+6.3f} 总分"
          f"  达1.2的格={over if over else '无'}")

print()
print("=" * 78)
print("B4  计数器闭合（seg 实测）")
print("=" * 78)
SEG = {
    16: dict(ops=[0, 18, 37, 316, 0, 0, 209, 0, 0, 0, 169, 0, 61, 0, 0, 0],
             el=[0, 632, 704, 13465, 0, 0, 4880, 0, 0, 0, 8992, 0, 4096, 0, 0, 0],
             get=[0, 0, 0, 56, 3, 0, 0, 0, 0, 0, 14, 0, 0, 0, 0, 0],
             st=[0, 0, 16, 14, 0, 0, 32, 0, 0, 0, 0, 16, 0, 0, 0, 0],
             sf=[0, 3, 1, 42, 0, 0, 3, 0, 0, 0, 0, 0, 1, 2, 0, 0]),
    15: dict(ops=[0, 18, 37, 289, 0, 0, 197, 0, 0, 0, 153, 0, 62, 0, 0, 0],
             el=[0, 826, 704, 11998, 0, 0, 4624, 0, 0, 0, 8000, 0, 4096, 0, 0, 0],
             get=[0, 0, 0, 52, 3, 0, 0, 0, 0, 0, 13, 0, 0, 0, 0, 0],
             st=[0, 0, 16, 13, 0, 0, 30, 0, 0, 0, 0, 15, 0, 0, 0, 0],
             sf=[0, 3, 1, 39, 0, 0, 3, 0, 0, 0, 0, 0, 1, 2, 0, 0]),
}
for n in (16, 15):
    d = SEG[n]
    print(f"  n={n}: ops={sum(d['ops'])} elems={sum(d['el'])} get={sum(d['get'])}"
          f" set={sum(d['st'])} setF={sum(d['sf'])}  drains(get+setF)={sum(d['get'])+sum(d['sf'])}")
print()
print("  逐段占比（n=16）:")
d = SEG[16]
tp = sum(d["ops"])
for i, nm in enumerate(["0entry", "1fill+rBInit", "2rowInit16", "3tridiagFwd", "4postFwd",
                        "5sturm", "6invit", "7invitOrth", "8ql", "9reorder5HD",
                        "10reflBwdQ", "11Wwrite", "12S6sign", "13gVwrite", "14", "15"]):
    if d["ops"][i] or d["el"][i] or d["get"][i] or d["st"][i] or d["sf"][i]:
        print(f"    {nm:<13} ops={d['ops'][i]:<5}({d['ops'][i]/tp*100:5.1f}%)"
              f" elems={d['el'][i]:<6} get={d['get'][i]:<4} set={d['st'][i]:<4} setF={d['sf'][i]}")

print()
print("=" * 78)
print("B5  UB 静态预算（源码公式自算 vs 仿真实测）")
print("=" * 78)


def smpad(n):
    return ((n + 7) // 8) * 8


def rows(n):
    return ((n + 15) // 16) * 16


def yw_(n):
    return 16 if n == 64 else (8 if n == 50 else 4)


def vpuse(n):
    pad, vst = smpad(n), rows(n)
    return 0 if (pad == n and vst == pad) else rows(n) * rows(n)


def s6f(n):
    pad, vst = smpad(n), rows(n)
    m = (8 if n == 50 else 1) if vst != pad else (8 if n == 64 else (8 if pad <= 16 else 4))
    return 7 * m * pad if m > 1 else 0


def invitf(n):
    return 3 * n * rows(n) + 8 * smpad(n)


def rbm(n):
    pad, vst, yw = smpad(n), rows(n), yw_(n)
    base = (2 * n * pad + 8 + vpuse(n) + (8 + yw) * pad + s6f(n) + invitf(n) + yw * vst)
    ubf = 188416 // 4
    room = (ubf - base - 5376 - vst) // (4 * vst + 8)
    m = ((n - 2 + 3) // 4) * 4
    if m > room:
        m = (room // 4) * 4
    m = (m // yw) * yw
    return max(m, yw)


def rbf(n):
    return (4 * rbm(n) + 1) * rows(n) + rbm(n) * 8


def alinefloats(n):
    pad = smpad(n)
    return (2 * n * pad + 8 + vpuse(n) + (8 + yw_(n)) * pad + s6f(n)
            + yw_(n) * rows(n) + rbf(n) + invitf(n))


for n in (15, 16):
    pad, vst = smpad(n), rows(n)
    aU = 8
    qU = n * n
    m1 = 8
    qb = 8
    sz = 3 * n
    sv = 8
    sec = 8
    iF = 6 * (n + 8)
    sm = alinefloats(n)
    tot = (aU + qU + n + m1 + qb + sz + sv + sec + sm) * 4 + iF * 4
    print(f"  n={n}: pad={pad} vst={vst} yw={yw_(n)} mr={rbm(n)} S6M_floats={s6f(n)}"
          f" VpUse={vpuse(n)} aliasVpQ={'Y' if vpuse(n)==0 else 'N'}")
    print(f"        Sm 内部: A={2*n*pad+8} Vp={vpuse(n)} P={(8+yw_(n))*pad}"
          f" S6={s6f(n)} PAY={yw_(n)*vst} RB={rbf(n)} INV={invitf(n)} = {sm}")
    print(f"        进程级: tA={aU} tQ={qU} tw={n} tM1={m1} tI={iF}(int) tQb={qb}"
          f" tSz={sz} tSv={sv} tSec={sec} tSm={sm}")
    print(f"        合计 = {tot} B   余量(对 EIGH_UB_USABLE=188416) = {188416-tot} B"
          f"   ({(188416-tot)/188416*100:.2f}%)")
