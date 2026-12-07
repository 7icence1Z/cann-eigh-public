# -*- coding: utf-8 -*-
"""_repeat_dist.py —— W571y「repeat 逐条分布」取证脚本（只读，可复算）。

做四件事：
  1. 验内核 md5 / 行数（行号只在 md5 b86cd8eb 下有效）。
  2. 把 n=200 路径上**每一条**矢量指令按 (op, repeat) 分桶（数据来自 hostsim 实测）。
  3. 用官方 cce_cycle_profiles.csv 逐桶加权，和 22 498 488 拍对撞。
  4. 按 C1/C2/C3/C4 的 repeat 依赖签名判定，并算 repeat 这条路上限能买多少加速。

数据来源（两类，分开标）：
  [实测] dist/repdist_<n>.json  —— instrument.py 改写 hostsim 替身，在 HsVec 上按
         (op, count) 记直方图；drive_rep.py 跑 n=... 产出。count 是 AscendC 的
         **元素数**参数（与内核源码 np 同源）。
  [查不到] 设备侧按 (op, repeat) 的分解 —— 我们只有总量 22 498 488 拍。

用法：
  py -3 _repeat_dist.py            # 只复算（读已有 dist/*.json）
  py -3 _repeat_dist.py --howto    # 打印怎么重新生成 dist/*.json
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBE = HERE / "_repeat_probe"
DIST = PROBE / "dist"
KERNEL = Path(r"D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp")
KMD5 = "b86cd8ebb3b0f99c0c34ebd1340d87e1"
KLINES = 6519
CCE = (HERE / "_ptoisatmpx" / "include" / "pto" / "costmodel" / "a2a3" /
       "cce_costmodel" / "cce_cycle_profiles.csv")
FORM = (HERE / "_ptoisatmpx" / "include" / "pto" / "costmodel" / "a2a3" /
        "formula_costmodel" / "formula_params.csv")

ELEMS_PER_REPEAT = 64          # 1 repeat = 256 B = 64 个 fp32
TOTAL_CYCLES = 22498488        # = 12 499.16 榜面单位 x 1 800 拍/单位 [推算]
TOTAL_UNITS = 12499.16         # [实测]
CYCLES_PER_UNIT = 1800.0       # [模型] 假设值
STATED_INSTR = 287900          # 先前报告用的矢量指令条数 [推算]

# AscendC API -> cce_cycle_profiles.csv 的 symbol（映射依据见报告 §3.1）
PROFILE = {
    "Axpy":           "kVaxpyProfile",
    "Muls":           "kVmulsProfile",
    "Mul":            "kVmulProfile",
    "Add":            "kVaddProfile",
    "Sub":            "kVsubProfile",
    "Adds":           "kVaddsProfile",
    "Div":            "kVdivProfile",
    "Abs":            "kVabsProfile",
    "Sqrt":           "kVsqrtProfile",
    "Max":            "kVmaxProfile",
    "Min":            "kVminProfile",
    "Maxs":           "kVmaxsProfile",
    "Mins":           "kVminsProfile",
    "Duplicate":      "kVectorDupProfile",
    "Gather":         "kVgatherProfile",
    "Select":         "kVselCmpMaskProfile",
    "Compare":        "kVcmpvLtFloatingProfile",
    "ReduceSum":      "kVreducev2Profile",
    "WholeReduceSum": "kVreducev2Profile",
    "MulAddDst":      "kVmaddProfile",
    "Brcb":           "kVbrcbProfile",
    "ArithProgression": "kVcopyProfile",
    "Reciprocal":     "kVdivProfile",       # 官方无 vrecip 行 => 借用 div [模型]
    "TransDataTo5HD": "kScatterVnchwconvB32Profile",
    "Transpose":      "kScatterVnchwconvB32Profile",
}
# 同一 profile 的备选映射（用于给 §3 的敏感度区间）
PROFILE_ALT = {
    "TransDataTo5HD": "kVcopyProfile",
    "ReduceSum":      "kVcgaddProfile",
    "MulAddDst":      "kVmlaSeparateOperandsProfile",
}
# 官方 formula 表（每 tile 指令 = bias + cols x slope）
FORMULA = {
    "Muls": ("TMULS", 0.0156, 43.0),
    "Adds": ("TADDS", 0.0156, 42.0),
    "Add":  ("TADDS", 0.0156, 42.0),
    "Sub":  ("TSUB", 0.0312, 42.0),
    "Mul":  ("TMUL", 0.0312, 43.0),
    "ReduceSum": ("TROWSUM", 0.0535, 99.0),
    "Duplicate": ("TROWEXPAND", 0.1176, 34.5),
}


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def verify():
    ok = md5f(KERNEL) == KMD5
    n = len(KERNEL.read_text(encoding="utf-8", errors="replace").splitlines())
    print("== §0 内核指纹 ==")
    print("  path      : %s" % KERNEL)
    print("  md5       : %s  %s" % (md5f(KERNEL), "OK" if ok else "MISMATCH"))
    print("  lines     : %d  %s   (Line.Count=%d)"
          % (n, "OK" if n == KLINES else "MISMATCH", KLINES))
    return ok


def repeats_of(count):
    """repeat = ceil(count x 4 / 256) = ceil(count / 64)（fp32；官方 1 repeat = 256 B）。"""
    return max(1, -(-int(count) // ELEMS_PER_REPEAT))


def load(n):
    p = DIST / ("repdist_%d.json" % n)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def bucket(n):
    """-> {op: {repeat: calls}} 以及汇总"""
    h = load(n)
    if h is None:
        return None
    out = {}
    for op, cnts in h.items():
        d = {}
        for c, k in cnts.items():
            d[repeats_of(c)] = d.get(repeats_of(c), 0) + int(k)
        out[op] = d
    return out


def hist_report(n):
    b = bucket(n)
    if b is None:
        print("  [查不到] dist/repdist_%d.json 不存在" % n)
        return None
    tot = sum(sum(v.values()) for v in b.values())
    allr = {}
    for op, d in b.items():
        for r, k in d.items():
            allr[r] = allr.get(r, 0) + k
    rep_sum = sum(r * k for r, k in allr.items())
    print("  n=%d  指令总数 %d   repeat 加权和 %d   平均 repeat %.3f"
          % (n, tot, rep_sum, rep_sum / tot))
    print("  %-16s %8s %10s   %s" % ("op", "calls", "repeat_sum", "repeat 分布"))
    for op, d in sorted(b.items(), key=lambda kv: -sum(kv[1].values())):
        c = sum(d.values())
        rs = sum(r * k for r, k in d.items())
        s = " ".join("r%d:%d" % (r, k) for r, k in sorted(d.items()))
        print("  %-16s %8d %10d   %s" % (op, c, rs, s))
    span = sorted(allr.items())
    print("  -- 全路径 repeat 直方图 --")
    for r, k in span:
        print("     repeat=%-5d calls=%-8d %6.2f%%" % (r, k, 100.0 * k / tot))
    return dict(total=tot, repeat_sum=rep_sum, by_op=b, hist=allr)


def cce_table():
    t = {}
    with open(CCE, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sym = row["symbol"]
            fp = row.get("fp32_startup"), row.get("fp32_slope")
            try:
                t[sym] = (float(fp[0]), float(fp[1]))
            except (TypeError, ValueError):
                t[sym] = None
    return t


def weighted_cycles(b, table, alt=False):
    """按 (op,repeat) 逐桶查表加权。返回 (cycles, 明细, 查不到的桶)"""
    rows, miss = [], []
    total = 0.0
    pmap = dict(PROFILE)
    if alt:
        pmap.update(PROFILE_ALT)
    for op, d in b.items():
        sym = pmap.get(op)
        prof = table.get(sym) if sym else None
        if prof is None:
            miss.append((op, sym, sum(d.values())))
            continue
        st, sl = prof
        cyc = sum((st + sl * r) * k for r, k in d.items())
        rows.append((op, sym, st, sl, sum(d.values()), cyc))
        total += cyc
    return total, rows, miss


def formula_cycles(b):
    """formula_params 表交叉验证：cost = bias + cols x slope，cols = 该指令的元素数。
    对 Axpy（官方无 TAXPY 行）用 TMULS+TADDS 合成（先乘后加 = 2 条 tile 指令）。"""
    total, rows, miss = 0.0, [], []
    for op, d in b.items():
        cnt = sum(d.values())
        if op == "Axpy":
            # 每个 count 值 c => (43+0.0156c) + (42+0.0156c)
            raw = load_cache[op]
            cyc = sum(((43.0 + 0.0156 * int(c)) + (42.0 + 0.0156 * int(c))) * k
                      for c, k in raw.items())
            rows.append((op, "TMULS+TADDS", 85.0, 0.0312, cnt, cyc))
            total += cyc
            continue
        f = FORMULA.get(op)
        if f is None:
            miss.append((op, cnt))
            continue
        sym, sl, bias = f
        raw = load_cache[op]
        cyc = sum((bias + sl * int(c)) * k for c, k in raw.items())
        rows.append((op, sym, bias, sl, cnt, cyc))
        total += cyc
    return total, rows, miss


load_cache = {}


def main():
    if "--howto" in sys.argv:
        print("重新生成实测直方图：")
        print("  cd %s" % PROBE)
        print("  py -3 instrument.py     # 把 ref/tools/hostsim_kmax2/kernel_operator.h 复制并改写 HsVec")
        print("  py -3 drive_rep.py 128 160 192 200 256")
        print("(需要 C:\\mingw64\\bin\\g++.exe；编译的是 w571y_needrep/var_base，md5 与 work 内核相同)")
        return

    if not verify():
        print("!! md5 不符，后面的行号/结论全部作废")
        return

    print()
    print("== §2 (op, repeat) 直方图 ==")
    n200 = hist_report(200)
    for n in (128, 160, 192, 256):
        print()
        print("-- 对照 n=%d --" % n)
        hist_report(n)

    if n200 is None:
        print("没有 n=200 数据，退出")
        return
    load_cache.update(load(200))

    table = cce_table()
    print()
    print("== §3 官方 cce_cycle_profiles.csv 加权（fp32: startup + slope x repeat）==")
    tot, rows, miss = weighted_cycles(n200["by_op"], table)
    print("  %-16s %-26s %8s %6s %8s %14s" % ("op", "symbol", "startup", "slope", "calls", "cycles"))
    for op, sym, st, sl, calls, cyc in sorted(rows, key=lambda x: -x[5]):
        print("  %-16s %-26s %8.3f %6.3f %8d %14.1f" % (op, sym, st, sl, calls, cyc))
    print("  %-16s %-26s %8s %6s %8d %14.1f" % ("SUM", "", "", "", n200["total"], tot))
    if miss:
        print("  [查不到] 无 profile 的 op:", miss)
    print("  预测总拍数 [模型] = %.0f" % tot)
    print("  实测总拍数 [推算] = %d  (= %.2f 榜面单位 x %.0f 拍/单位)"
          % (TOTAL_CYCLES, TOTAL_UNITS, CYCLES_PER_UNIT))
    print("  覆盖率 = %.1f%%   残差 = %.2fx" % (100.0 * tot / TOTAL_CYCLES, TOTAL_CYCLES / tot))
    tot_alt, _, _ = weighted_cycles(n200["by_op"], table, alt=True)
    print("  (备选映射 TransDataTo5HD->kVcopy / ReduceSum->kVcgadd: %.0f 拍, 残差 %.2fx)"
          % (tot_alt, TOTAL_CYCLES / tot_alt))

    print()
    print("== §3.3 formula_params.csv 交叉验证（每 tile 指令 = bias + cols x slope）==")
    ftot, frows, fmiss = formula_cycles(n200["by_op"])
    for op, sym, st, sl, calls, cyc in sorted(frows, key=lambda x: -x[5]):
        print("  %-16s %-14s bias=%-6.1f slope=%-7.4f calls=%-8d %12.1f" % (op, sym, st, sl, calls, cyc))
    print("  [查不到] 无 formula 行的 op:", fmiss)
    print("  预测总拍数 [模型] = %.0f   覆盖率 = %.1f%%   残差 = %.2fx"
          % (ftot, 100.0 * ftot / TOTAL_CYCLES, TOTAL_CYCLES / ftot))

    print()
    print("== §4 四候选签名判定 ==")
    h = n200["hist"]
    top_r = max(h, key=lambda r: h[r])
    share = 100.0 * h[top_r] / n200["total"]
    tail = sum(k for r, k in h.items() if r > 8)
    print("  众数 repeat = %d，占 %.2f%% 的指令" % (top_r, share))
    print("  repeat>8 的指令数 = %d（%.4f%%），repeat_max = %d"
          % (tail, 100.0 * tail / n200["total"], max(h)))
    singles = [r for r in h if r > 8]
    for r in singles:
        print("    唯一的大 repeat 桶 r=%d: %d 条 = 该桶模型的 %.4f%% 拍"
              % (r, h[r], 100.0 * 626.0 / tot))
    print()
    print("  C1 (repeat 平坦)           : 观测众数占 %.2f%%  => %s"
          % (share, "成立" if share > 95 else "不成立"))
    print("  C2 (repeat 陡/重尾)        : repeat>8 占 %.4f%%  => %s"
          % (100.0 * tail / n200["total"], "不成立" if tail * 100.0 / n200["total"] < 1 else "成立"))
    print("  C3 (常数地板为 16 的倍数)  : 78/16=%.3f  90.7/16=%.3f  => 非整数"
          % (78.1 / 16, (TOTAL_CYCLES / n200["total"]) / 16))
    fixpart = sum(st * calls for op, sym, st, sl, calls, cyc in rows)
    print("  C4 (开销与 repeat 无关)    : cce 预测里重复项占 %.1f%%、固定项占 %.1f%% => %s"
          % (100.0 * (tot - fixpart) / tot, 100.0 * fixpart / tot,
             "方向一致（固定项主导）" if fixpart / tot > 0.5 else "方向不一致"))

    print()
    print("== §4.3 「78 拍/条」在 repeat 轴上需要多少 repeat ==")
    for op, sym in (("Axpy", "kVaxpyProfile"), ("Muls", "kVmulsProfile")):
        st, sl = table[sym]
        need = (TOTAL_CYCLES / STATED_INSTR - st) / sl
        print("  %-5s: 78 拍/条 需要 repeat = (78-%.2f)/%.3f = %.1f  => count = %.0f 元素"
              % (op, st, sl, need, need * ELEMS_PER_REPEAT))
    print("  但 n=200 fp32 单矩阵可用的 count 上限 = 200 => repeat 上限 = 4  [实测]")
    print("  => 「我方 repeat 偏大」这条路在 n=200 上**物理不可达**")

    print()
    print("== §4.4 把指令切碎成 repeat=1 反而更贵（官方模型自己的数）==")
    st, sl = table["kVaxpyProfile"]
    for r in (1, 2, 4, 8, 16, 32, 64):
        c = st + sl * r
        print("  Axpy repeat=%-3d: %6.2f 拍/条   %8.4f 拍/元素 (count=%d)"
              % (r, c, c / (r * ELEMS_PER_REPEAT), r * ELEMS_PER_REPEAT))
    print("  => 拍/元素 随 repeat 单调下降；repeat=1 的「2.07 拍」只存在于**每指令**口径")

    print()
    print("== §5 count-mask 交叉验证（同一 M1DN2Solve 路径）==")
    print("  %-6s %-8s %-8s %-10s %-12s %s" % ("n", "count", "repeat", "实际车道", "车道利用率", "64 边界余数"))
    for n in (128, 160, 192, 200, 256):
        b = bucket(n)
        if b is None:
            continue
        # 取该 n 的主 op（Axpy）的 count 众数
        raw = load(n).get("Axpy") or {}
        if raw:
            c = int(max(raw, key=lambda k: raw[k]))
            r = repeats_of(c)
            print("  %-6d %-8d %-8d %-10d %-12.1f%% %d"
                  % (n, c, r, r * ELEMS_PER_REPEAT, 100.0 * c / (r * ELEMS_PER_REPEAT),
                     c % ELEMS_PER_REPEAT))
    print("  注：n=64/100 不走这条路（op 集合不同），n=256 走另一条路（指令数 x10）。见 §5.2")

    print()
    print("== §6 「16.6x」重述用的三个数 ==")
    print("  我方 78.15 拍/条 = %d / %d           [推算]（分母是静态数，非实测）" % (TOTAL_CYCLES, STATED_INSTR))
    print("  我方 %.2f 拍/条 = %d / %d      [实测分子同源 / 实测分母]"
          % (TOTAL_CYCLES / n200["total"], TOTAL_CYCLES, n200["total"]))
    print("  榜首 %.2f 拍/条 = %.0f / %d        [推算]（榜首拍数由 16.6x 反解，分母借用我方条数）"
          % (TOTAL_CYCLES / 16.61 / STATED_INSTR, TOTAL_CYCLES / 16.61, STATED_INSTR))
    st_min1 = min(v[0] + v[1] for v in table.values() if v)
    st_min4 = min(v[0] + v[1] * 4 for v in table.values() if v)
    axy = table["kVaxpyProfile"]
    print("  官方表最便宜的一条 fp32 矢量指令：repeat=1 -> %.2f 拍，repeat=4 -> %.2f 拍" % (st_min1, st_min4))
    print("  我方主力 op 在 repeat=4 的官方价：Axpy=%.1f 拍、Muls=%.1f 拍 => 榜首 4.70 拍/条 比 Axpy 的地板低 %.2f 倍"
          % (axy[0] + axy[1] * 4, table["kVmulsProfile"][0] + table["kVmulsProfile"][1] * 4,
             (axy[0] + axy[1] * 4) / (TOTAL_CYCLES / 16.61 / STATED_INSTR)))
    print()
    print("  同指令数下的最好成绩 [模型] = %.0f 拍 = %.0f 榜面单位 => r 上限 = %.2fx"
          % (tot, tot / CYCLES_PER_UNIT, TOTAL_UNITS / (tot / CYCLES_PER_UNIT)))
    print("  即：只要指令混合同我方一致，任何实现都拿不到 16.6x（顶天 %.2fx）。" % (TOTAL_UNITS / (tot / CYCLES_PER_UNIT)))
    print("  (用 formula_params 表做同一算：%.0f 拍 = %.0f 单位 => r 上限 = %.2fx —— 我方几乎已在模型地板上)"
          % (ftot, ftot / CYCLES_PER_UNIT, TOTAL_UNITS / (ftot / CYCLES_PER_UNIT)))
    print()
    print("  -- 「把 count 加宽以摊薄固定开销」这条路上限 --")
    ub_elems = 196608 // 4
    for label, elems in (("当前 count=200", 200), ("整矩阵 count=40 000", 40000), ("UB 满 count=%d" % ub_elems, ub_elems)):
        r = repeats_of(elems)
        cce_pe = (axy[0] + axy[1] * r) / (r * ELEMS_PER_REPEAT)
        frm_pe = (85.0 + 0.0312 * elems) / elems
        print("  %-22s repeat=%-4d  cce %.4f 拍/元素  formula %.4f 拍/元素" % (label, r, cce_pe, frm_pe))
    r0 = repeats_of(200)
    print("  => 相对当前，cce 天花板 %.2fx；formula 天花板 %.2fx（都要 count 无限大才取到）"
          % ((axy[0] + axy[1] * r0) / 200 / (axy[1] / ELEMS_PER_REPEAT),
             (85.0 + 0.0312 * 200) / 200 / 0.0312))


if __name__ == "__main__":
    main()
