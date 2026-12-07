# 独立核算 :6171/:6197 UB 预算（不用任何二手数字）
# 全部公式逐行对应 linalg_eigh.cpp (md5 b86cd8eb...) :2779-2790 / :3030-3096 / :6138-6171
# 以及 var_pA_safe (md5 a5da8695...) :6185-6197
UB = 188416          # linalg_eigh_tiling.h:25  EIGH_UB_USABLE (B)
UBF = UB // 4        # 47104 float

def pad_of(n): return (n + 7) // 8 * 8
def rows_of(n): return (n + 15) // 16 * 16
def yw_of(n):  return 16 if n == 64 else (8 if n == 50 else 4)

def vpuse(n):
    pad, vst = pad_of(n), rows_of(n)
    return 0 if (pad == n and vst == pad) else rows_of(n) * rows_of(n)

def s6m(n):
    pad, vst = pad_of(n), rows_of(n)
    if vst != pad: return 8 if n == 50 else 1
    if n == 64: return 8
    return 8 if pad <= 16 else 4

def s6f(n):
    m = s6m(n)
    return 7 * m * pad_of(n) if m > 1 else 0

def invit(n):  return 3 * n * rows_of(n) + 8 * pad_of(n)

def rbm(n):
    pad, vst, yw = pad_of(n), rows_of(n), yw_of(n)
    base = 2*n*pad + 8 + vpuse(n) + (8+yw)*pad + s6f(n) + invit(n) + yw*vst
    room = (UBF - base - 5376 - vst) // (4*vst + 8)
    m = ((n - 2 + 3) // 4) * 4
    if m > room: m = (room // 4) * 4
    m = (m // yw) * yw
    if m < yw: m = yw
    return m, base, room

def rbf(n):
    mr = rbm(n)[0]
    return (4*mr + 1) * rows_of(n) + mr * 8

def line_floats(n):
    pad, yw = pad_of(n), yw_of(n)
    return (2*n*pad + 8 + vpuse(n) + (8+yw)*pad + s6f(n)
            + yw*rows_of(n) + rbf(n) + invit(n))

def budget(n, lane):
    aLine = (n >= 1 and n <= 64)          # kSmallALine=true, kSmallALineMaxN=64
    smUb  = (n >= 1 and n <= 64) and not aLine
    n2Ub  = (n > 64) and (n <= 200) and (pad_of(n) == n)
    m1  = 8 if (smUb or n2Ub or aLine) else ((6*n*n + 10*n + 16) if n <= 25 else ((12*n*n + 24*n + 208) if n <= 50 else 8))
    aU  = 8 if (smUb or n2Ub or aLine) else ((n*n) if n <= 50 else n)
    qU  = (n*n) if (smUb or n2Ub or aLine) else ((n*n) if n <= 50 else n)
    iF  = 6*(n+8) if n <= 256 else 8
    kcS50 = (n + 7)//8*8
    qb  = 8 if (smUb or n2Ub or aLine) else (23680 if n == 64 else ((n*kcS50*(2 if True else 1) + kcS50) if n <= 50 else (n*((min(n,128)+7)//8)*8)))
    sz  = 3*n
    kBW = min(n, 128)
    sv  = 8 if n <= 50 else ((kBW + 7)//8)*8
    sec = 8                                  # secFits needs n>=128 -> false for n<=64
    sm  = line_floats(n) if aLine else (0 if smUb else 8)
    tot = (aU + qU + n + m1 + qb + sz + sv + sec + sm + lane) * 4 + iF * 4
    return dict(n=n, pad=pad_of(n), vst=rows_of(n), yw=yw_of(n), aU=aU, qU=qU, m1=m1,
                qb=qb, sz=sz, sv=sv, sec=sec, sm=sm, iF=iF, mr=rbm(n)[0],
                totB=tot, marginB=UB - tot, usedPct=100.0*tot/UB)

print(f"EIGH_UB_USABLE = {UB} B = {UBF} float\n")
hdr = ("n", "pad", "vst", "yw", "mr", "smFloats", "体B(不含lane)", "余量B(lane=0)", "余量B(lane=1408)", "余量B(lane=1216)", "余量B(lane=1024)")
print("%-4s %-4s %-4s %-3s %-3s %-9s %-14s %-15s %-16s %-16s %-16s" % hdr)
for n in (15, 16, 50, 64, 200, 256):
    b0  = budget(n, 0)
    b14 = budget(n, 1408)
    b12 = budget(n, 1216)
    b10 = budget(n, 1024)
    print("%-4d %-4d %-4d %-3d %-3d %-9d %-14d %-15d %-16d %-16d %-16d" %
          (n, b0["pad"], b0["vst"], b0["yw"], b0["mr"], b0["sm"], b0["totB"],
           b0["marginB"], b14["marginB"], b12["marginB"], b10["marginB"]))
print("\n# 逐项（n<=64 的 aLine 路径）")
for n in (15, 16, 50, 64):
    b = budget(n, 1408)
    print(f"n={n:3d}: aU={b['aU']} qU={b['qU']}(={n*n}) wid={n} m1={b['m1']} qb={b['qb']} "
          f"sz={b['sz']} sv={b['sv']} sec={b['sec']} sm={b['sm']} iF={b['iF']} lane=1408 "
          f"=> {b['totB']} B / {UB} B, 余 {b['marginB']} B ({b['usedPct']:.2f}%)")
print("\n# M1DALineRbM 内部量")
for n in (15, 16, 50, 64):
    mr, base, room = rbm(n)
    print(f"n={n:3d}: base={base} room={room} => mr={mr}  RbFloats={rbf(n)}  Invit={invit(n)}  S6={s6f(n)}  VpUse={vpuse(n)}")
print("\n# 校核：文档声称 n=64 现状 179040 B / 余 9376 B")
print("   实算 n=64 (lane=0): totB=%d, 余=%d" % (budget(64,0)["totB"], budget(64,0)["marginB"]))
