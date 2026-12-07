# -*- coding: utf-8 -*-
"""按源码的循环次数把 count_stmts.py 的**静态**语句数展开成**动态**执行数。

只对 n <= 16 的 aLine 快路建模（pad == vst == 16、mr == 16、段6 m == 8），
这一段没有 Sturm 也没有 InvitOrth，逐段可枚举。每条数字后面标了源码行号。

用法：
    python dyncount.py --n 16
    python dyncount.py --all

校验基准（AGENTS.md §0a.3，_fnprof 在 hostsim 上数出来的真值）：
    n=15 813 条、n=16 853 条 —— 本脚本稳定低估 2.6~3.2%（漏掉入口/一次性语句约 20 条）。
"""
import argparse
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def pad_of(n):
    return (n + 7) // 8 * 8


def seg0_fill(n, pad, vst):
    """M1DS0FillUb：L3773 输入 n 条 DataCopyPad；L3793-3806 每 16 行一次 TransDataTo5HD；
    L3816-3830 整块 Muls + 逐行 Muls 做镜像。返回 (DMA 条数, 向量语句)"""
    dma = n
    rg = (vst + 15) // 16          # rg*16 < vst
    vec = rg                       # TransDataTo5HD
    if pad == n:
        vec += (n + 3) // 4        # 4 行一次 Muls
    else:
        vec += n                   # 有 padding：一行一拷
    vec += n - 1                   # 镜像半：r = 1..n-1
    return dma, vec


def row_batch_init(mr):
    """M1DRowBatchInit L3881-3905：mr 条 tCoef + mr 条 tCoef8 + (mr-1) 条 Gather"""
    return mr + mr + (mr - 1)


def seg1_k(n, mr):
    """段1 体 L4632-4736。每 k：19 条固定 + ceil(cnt/4) 条 y 累加 MulAddDst（cnt<=mr 时一趟）"""
    tot, steps, chain = 0, 0, 0
    for k in range(0, n - 2):
        cnt = n - (k + 2)
        y = (cnt + 3) // 4         # floor(cnt/4) 条 + 余数 1 条 = ceil(cnt/4)
        tot += 19 + y
        steps += 1
        chain += y + 3 + 2         # y 累加链 + 3 条 Add 折树 + Mul/ReduceSum
    return tot, steps, chain


def seg5_k(n, vst):
    """段5 体 L4903-4952。每 k：9 条固定 + ceil(cnt/4) 条 MulAddDst；循环内**零**同步"""
    tot, steps, chain = 0, 0, 0
    for k in range(n - 3, -1, -1):
        cnt = n - (k + 2)
        y = (cnt + 3) // 4
        tot += 9 + y
        steps += 1
        chain += y + 3 + 2
    return tot, steps, chain


def invit(n, vst):
    """M1DALineInvit L4160-4243。LDLT 只算一次（L4189-4201），
    kInvitIter=2 轮（L3996）前代 L4213-4215 / 回代 L4218-4221 / 归一化 L4230-4237"""
    tot = 1                      # L4174 常数行 Gather（pad == vst 时一趟）
    tot += 2                     # L4182-4183 lOne / lLo
    tot += 4                     # L4189-4192 首主元
    for i in range(1, n):
        tot += 6 + (1 if i + 1 < n else 0)      # L4194-4200
    per_iter = 1 + (n - 1) + 1 + 2 * (n - 1) + 3 + 2
    tot += 2 * per_iter
    chain = 2 * ((n - 1) + 2 * (n - 1))         # 前代串行 + 回代串行（含 lT 累加）
    return tot, chain


def seg6(n, pad, vst):
    """段6 L5025-5073，m = 8（M1DALineS6M），nG = ceil(n/8)"""
    m = 8
    nG = (n + m - 1) // m
    fill = nG * m - n
    tot = (1 if fill > 0 else 0) + 5
    tot += nG * (1 + (m - 1) + 1)               # 第一遍
    tot += m - 1                                # MX 复制到每块
    tot += nG * (7 + (m - 1) + 5 + 1)           # 第二遍
    tot += m - 1                                # AC 折叠
    tot += 5                                    # SG 映射
    tot += m                                    # SG 复制到每块
    tot += nG                                   # 整列乘 ±1
    return tot


def report(n):
    pad, vst = pad_of(n), (n + 15) // 16 * 16
    mr = 16                     # M1DALineRbM 在 n<=16 时 room 远大于 n-2（≤544）
    dma, s0 = seg0_fill(n, pad, vst)
    rbi = row_batch_init(mr)
    s1, st1, c1 = seg1_k(n, mr)
    s5, st5, c5 = seg5_k(n, vst)
    inv, cinv = invit(n, vst)
    s6 = seg6(n, pad, vst)
    tot = s0 + rbi + s1 + inv + s5 + s6
    print("n=%d  pad=%d vst=%d mr=%d m6=8" % (n, pad, vst, mr))
    print("  段0  输入 DMA %2d 条 + 向量 %3d 条        (L3773 / L3793-3830)" % (dma, s0))
    print("  建表  %3d 条（一次/kernel）              (L3881-3905)" % rbi)
    print("  段1   %3d 条 / %2d 步 = %.2f 条/步         (L4632-4736)" % (s1, st1, s1 / st1))
    print("  段2a  %3d 条（withZ=false ⇒ 0，纯标量）   (L4057-4110)" % 0)
    print("  段2b  %3d 条（其中 %d 条串行链）          (L4189-4243)" % (inv, cinv))
    print("  段5   %3d 条 / %2d 步 = %.2f 条/步         (L4903-4952)" % (s5, st5, s5 / st5))
    print("  段6   %3d 条                             (L5025-5073)" % s6)
    print("  段4   %3d 条（fastIt=true 时跳过）        (L4849-4878)" % 0)
    print("  ---- 合计向量语句 %d 条；同步对 %d 对（段1 3 对/步 + 段0 2 对 + 段6 1 对）"
          % (tot, 3 * st1 + 3))
    if n in (15, 16):
        fn = {15: 813, 16: 853}[n]
        print("  _fnprof 真值 %d 条 ⇒ 本枚举偏差 %+.1f%%" % (fn, 100.0 * (tot - fn) / fn))
    return tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        for n in (9, 15, 16):
            report(n)
    else:
        report(a.n or 16)
