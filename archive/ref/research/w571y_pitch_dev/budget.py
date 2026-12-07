# -*- coding: utf-8 -*-
"""budget.py -- 复算 n=256 的 UB 账，并生成「行距 -> blkStride -> 拍数」全盘审计表。

UB 公式照抄 linalg_eigh.cpp:7187-7235（行号为审计原文 7655 行版）。
拍数模型用官方 UbConflictCalculator（见 _pdf_tmp/msop/ub_conflict.cpp）：
  单个 operand 取 i in [0,8) 的 blockAddr = i*blockStride*32 + addr，
  冲突拍数 = 同一 bank-group/bank 的最大重数；
  等价闭式（已与官方源码逐值核对）：beats = max(1, gcd(blockStride, 16) / 2)
"""
UB = 188416
E = (lambda n: ((n + 7) // 8) * 8)

def beats(s):
    from math import gcd
    return max(1, gcd(s, 16) // 2)


def ub_budget(n, kcs129=False):
    kSmallUbMaxN, kN200UbMaxN, kBackW = 64, 200, 128
    kSecPlanes, kSecChunk, kDvChunk = 38, 64, 64
    pad = E(n)
    aLine = (n >= 1) and (n <= 64)          # kSmallALineMaxN = 64
    smUb = (n >= 1) and (n <= kSmallUbMaxN) and not aLine
    n2Ub = (n > kSmallUbMaxN) and (n <= kN200UbMaxN) and (pad == n)
    m1 = 8 if (smUb or n2Ub or aLine) else (6 * n * n + 10 * n + 16 if n <= 25
                                            else (12 * n * n + 24 * n + 208 if n <= 50 else 8))
    aU = 8 if (smUb or n2Ub or aLine) else (n * n if n <= 50 else n)
    qU = (n * n) if (smUb or n2Ub or aLine) else (n * n if n <= 50 else n)
    iF = 6 * (n + 8) if n <= 256 else 8
    kBW = min(n, kBackW)
    kcS50 = pad
    bt_pitch = 129 if kcs129 else 128
    qb = (8 if (smUb or n2Ub or aLine) else
          (23680 if n == 64 else
           ((n * kcS50 * 2 + kcS50) if n <= 50 else n * bt_pitch)))
    sz = 3 * n
    sv = 8 if n <= 50 else (E(kBW) + (8 if kcs129 else 0))
    SP = ((n + 9) // 8) * 8
    secWant = 8 if n < 128 else (6 * SP + kSecPlanes * kSecChunk)
    secBaseB = (aU + qU + n + m1 + qb + sz + sv) * 4 + iF * 4
    secAddB = secWant * 4 - (4 * SP + 14 * kDvChunk) * 4
    secRoomB = UB - secBaseB
    secFits = (128 <= n <= 256) and not n2Ub and \
              (secBaseB + secWant * 4 <= UB) and (4 * secAddB <= secRoomB)
    sec = secWant if secFits else 8
    sm = 8   # aLine/smUb/n2Ub 全假；aLine 时另有 M1DALineFloats，但 n>64 不进入
    total = (aU + qU + n + m1 + qb + sz + sv + sec + sm) * 4 + iF * 4
    return dict(n=n, pad=pad, gates="aLine=%d smUb=%d n2Ub=%d" % (aLine, smUb, n2Ub),
                m1=m1, aU=aU, qU=qU, qb=qb, bt_pitch=bt_pitch, sz=sz, sv=sv,
                iF=iF, SP=SP, secWant=secWant, sec=sec, secBaseB=secBaseB,
                secAddB=secAddB, secRoomB=secRoomB, secFits=secFits,
                totalB=total, leftB=UB - total)


PITCHES = [
    # (常量, 定义/使用行, 值表达式, 用途, 消费者)
    ("kcS", "2530 / 2600", "min(ceil8(k),128)", "Dlaed3 n23/n12 GEMM 的 bt 行距",
     "bt.SetValue(tt*kcS+cc) 标量；Axpy(ac, bt[(tt-1)*kcS], av, kk) 连续 kk<=kcS"),
    ("kcS（改动 3）", "2530 / 2600", "129（k>=128 时）", "同上",
     "同上 —— 但 (tt-1)*129 float = 12 B mod 32 B"),
    ("kcS50", "7203 / 7447", "ceil8(n)", "tQb 里 gacc 的起始偏移 n*kcS50（不是行距）",
     "LocalTensor 切片偏移；2c hi/lo 平面行距"),
    ("kcS（M1DTriagUbF32）", "6584 -> 5821..5923", "ceil8(n)", "hi/lo 平面行距",
     "Ahi[r*kcS] 连续段 Axpy / Gather"),
    ("kBackW", "6324", "128", "回溯分块列宽", "DataCopyPad blockLen / 标量"),
    ("pad (vst)", "4356 附近 M1DSmPad", "ceil8(n)", "n<=64 单 tile 行距",
     "dstRepStride = pad/8（RepStride，不是 BlkStride）"),
    ("dstStride", "3956", "任意 pad 倍数", "行合批 dst 行距",
     "rp.dstRepStride = dstStride/8（整数除法 ⇒ 必须是 8 的倍数）"),
    ("kSturmLanes", "4356", "64", "Sturm 行距恒 64", "dstRepStride = 8"),
    ("kSecChunk / kDvChunk", "1423 / 1232", "64 / 64", "secular tile 的 lane 宽度",
     "连续 64 float 向量"),
    ("ldZ", "621 附近", "n", "Z 的行距", "tf_get/tf_set 标量（TwoFloat 交错）"),
]


def main():
    print("=" * 100)
    print("A) n=256 UB 账（公式照抄 :7187-7235）。EIGH_UB_USABLE = %d B" % UB)
    for n in (64, 128, 200, 256):
        b = ub_budget(n)
        print(" n=%-3d %s  m1=%-6d qb=%-6d sv=%-4d sec=%-5d 合计=%d B  余量=%d B  (%.1f%%)"
              % (n, b["gates"], b["m1"], b["qb"], b["sv"], b["sec"], b["totalB"],
                 b["leftB"], 100.0 * b["leftB"] / UB))
    b0 = ub_budget(256)
    b1 = ub_budget(256, kcs129=True)
    print("\n 改动 3 在 n=256 上的 UB 增量：")
    print("   bt  pitch 128->129 : qbFloats %d -> %d  (+%d float = +%d B)"
          % (b0["qb"], b1["qb"], b1["qb"] - b0["qb"], (b1["qb"] - b0["qb"]) * 4))
    print("   ac  svFloats 128->136 : %d -> %d (+%d B)"
          % (b0["sv"], b1["sv"], (b1["sv"] - b0["sv"]) * 4))
    print("   合计 +%d B，改后余量 %d B -> %d B（仍 < UB，所以 UB 账能过）"
          % (b1["totalB"] - b0["totalB"], b0["leftB"], b1["leftB"]))
    print("   ★ 但这是 4 处编辑（2530/2600/7207/7212），不是任务书说的「一处」")

    print("\n" + "=" * 100)
    print("B) 全盘行距审计：把每个行距【当成 BlkStride】时的拍数，以及它的真实用途")
    hdr = "%-22s %-14s %-18s %-9s %-6s %-8s %s" % (
        "常量", "行", "值", "B/行", "块/行", "若作BlkStride拍数", "真实消费者")
    print(hdr)
    print("-" * len(hdr))
    for name, ln, expr, use, cons in PITCHES:
        if "129" in expr:
            p = 129
        elif "ceil8" in expr:
            p = 256
        elif "min(" in expr:
            p = 128
        elif name.startswith("kBackW") or name.startswith("kSturm") or "kSec" in name:
            p = 128 if name.startswith("kBackW") else 64
        elif "pad" in expr or "dstStride" in name:
            p = 256
        else:
            p = 256
        by = 4 * p
        blk = by / 32.0
        bt = beats(int(blk)) if blk == int(blk) else None
        print("%-22s %-14s %-18s %-9d %-6s %-14s %s"
              % (name, ln, expr, by, ("%g" % blk), (("%d 拍" % bt) if bt else "非整数块"),
                 cons))
    print("\n★ 结论：本 kernel 里 BlkStride 只取过 0 和 1（:3953-3955、:4392-4394 两处），")
    print("  行推进一律走 RepStride（:3956 dstRepStride = dstStride/8）。")
    print("  官方冲突模型只统计「一个 repeat 内 8 个 DataBlock」的地址，即只看 BlkStride；")
    print("  BlkStride 恒为 1 时 8 个块是连续 32 B 块 -> 8 个不同 bank 组 -> 恒 1 拍。")
    print("  ⇒ 任何「行距 / pitch」在本 kernel 的向量指令里都不可能造成 8 拍冲突。")


if __name__ == "__main__":
    main()
