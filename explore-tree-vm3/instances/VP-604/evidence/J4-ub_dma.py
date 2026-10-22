#!/usr/bin/env python3
"""W24-VP604 J4: 按 kernel 源码公式复现 UB 分配字节数 + DMA 次数（与 kernel 逐式对应）。
   源码: W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp L15(alignUp8) L57 L64-78 L134/L150/L196
   上限: Ascend910B(__NPU_ARCH__==2201) TOTAL_UB_SIZE = 192*1024 = 196608 B;
         TOTAL_VEC_LOCAL_SIZE = 184*1024 = 188416 B (TPipe VECCALC 实际可用)"""
au8 = lambda x: (x + 7) & ~7

def calc(m, n, k, R):
    mp = au8(m)
    rowForA = (R * n + 7) & ~7
    rowForB = au8(R) * k
    rowAlloc = max(rowForA, rowForB)
    tRow = rowAlloc * 4 + 32
    tForA = au8(R) * n
    tForB = au8(R) * k
    tAlloc = max(tForA, tForB)
    tT = tAlloc * 4 + 32
    tCol = tC = tV = tX = mp * 4 + 32
    tSol = (n * k + 7) // 8 * 32 + 32
    tS = au8(n) * 4 + 32
    total = tRow + tT + tCol + tC + tV + tX + tSol + tS
    nblk = (m + R - 1) // R
    dma = {"A_fn_read": nblk, "A_tr_read": nblk, "A_tr_write(2*n/块)": 2 * n * nblk,
           "B_tr_read": nblk, "B_tr_write(2*k/块)": 2 * k * nblk}
    return dict(R=R, mp=mp, rowAlloc=rowAlloc, tAlloc=tAlloc, tRow=tRow, tT=tT,
                tCol=tCol, tSol=tSol, tS=tS, total=total, nblk=nblk, nblk_exact=(m % R == 0),
                dma=dma, dma_total=sum(dma.values()))

M, N, K = 128, 64, 4
LIM_TOTAL, LIM_VEC = 196608, 188416
print(f"## UB 占用（shape m={M} n={N} k={K}, mp={au8(M)}；上限 TOTAL_UB_SIZE={LIM_TOTAL}B / VEC_LOCAL={LIM_VEC}B）")
print(f"{'R':>4} {'tRow':>6} {'tT':>7} {'tCol~tX(×4)':>12} {'tSol':>5} {'tS':>5} {'合计B':>7} {'占VEC%':>7} {'超限?':>6}")
res = {}
for R in (4, 8, 16, 32):
    r = calc(M, N, K, R); res[R] = r
    print(f"{R:>4} {r['tRow']:>6} {r['tT']:>7} {r['tCol']*4:>12} {r['tSol']:>5} {r['tS']:>5} "
          f"{r['total']:>7} {100.0*r['total']/LIM_VEC:>6.2f}% {'否' if r['total']<=LIM_TOTAL else '是(禁发)':>6}")
print()
print(f"## DMA 次数（每 batch；块数=ceil(m/R)，m={M} ⇒ 四档均整除、无尾块）")
print(f"{'R':>4} {'块数':>4} {'A范数读':>7} {'A转读':>6} {'A转写':>7} {'B转读':>6} {'B转写':>6} {'总DMA':>7} {'相对R=8':>8}")
base = res[8]["dma_total"]
for R in (4, 8, 16, 32):
    r = res[R]; d = r["dma"]
    print(f"{R:>4} {r['nblk']:>4} {d['A_fn_read']:>7} {d['A_tr_read']:>6} {d['A_tr_write(2*n/块)']:>7} "
          f"{d['B_tr_read']:>6} {d['B_tr_write(2*k/块)']:>6} {r['dma_total']:>7} {r['dma_total']/base:>7.2f}x")
print()
print("## 预期 time 变化（模型：T = f·T_dma + (1-f)·T_other，T_other 与 R 无关）")
print("   仅 DMA 项随 R 变；f = DMA 固定开销占比（未知，需真机标定）")
for R in (4, 16, 32):
    ratio = res[R]["dma_total"] / base
    print(f"   R={R:<2}: DMA 次数 {ratio:.2f}x ⇒ ΔT/T ≈ -f·(1-{ratio:.2f}) = "
          f"{(ratio-1)*20:+.1f}% ~ {(ratio-1)*50:+.1f}%  (f=0.2~0.5；正=变慢, 负=变快)")
print()
print("## 尾部块核算（m 非 R 整除时 Re<R 路径是否可达）")
for R in (4, 8, 16, 32):
    r = calc(100, 32, 2, R)
    print(f"   m=100 R={R:<2}: 块数={r['nblk']} 整除={r['nblk_exact']} Re尾={100 - (r['nblk']-1)*R} UB合计={r['total']}B")
