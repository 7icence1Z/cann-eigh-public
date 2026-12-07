#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
_sync_rederive.py —— n=200 (`M1DN2Solve`) 的 V_S / S_V 分开计数、分开定价
================================================================================
配套文档: D:/cann2026/ref/research/W571y_N200_SYNC_REDERIVE.md
只读源码, 不写 work/。输出 stdout (UTF-8)。

用法:
    python _sync_rederive.py
    python _sync_rederive.py --src <path> --csv <dir>

校验锚点（任务书给定 / 上一轮已数过）:
    bytes 272575 / lines 6519 / md5 b86cd8ebb3b0f99c0c34ebd1340d87e1
    M1DN2Solve 函数体 :4531-4978 内 SetFlag<V_S> 站点 16、SetFlag<S_V> 站点 11
"""
import argparse, hashlib, os, re, sys, glob, csv as _csv
from collections import OrderedDict

DEF_SRC = r"D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp"
DEF_CSV = r"D:\cann2026\ref\research\w571y_910bacc"
EXP_BYTES, EXP_LINES, EXP_MD5 = 272575, 6519, "b86cd8ebb3b0f99c0c34ebd1340d87e1"
FN_LO, FN_HI = 4531, 4978      # M1DN2Solve 闭区间（花括号匹配确证）
N = 200

# ── 实测口径常量 ────────────────────────────────────────────────────────────
T_TOTAL = 22_498_488           # [实测] n=200 格实耗拍 = 12 499.16 榜面单位 x 1800
V_INSTR = 287_900              # [静态分析] 六相矢量指令总条数
LANES_CYC = 4                  # [模型] np=200 / 64 lane -> ceil = 4 拍纯 ALU

# 站点表: 行号 -> (类别, 相, 位置, 计数键, 是否在 n=200 运行时执行, 说明)
# 全部 [实测] 逐字读 :4485-4978
SITES = OrderedDict([
    # ── 相 ② 三对角化 :4586-4633  外层 k 环 198 轮, 每轮 3 V_S + 3 S_V ────
    (4607, ("S_V", "② 三对角化", "k 环内", "K2",     True,  "标量写完 Sm[DO/EO/RO] -> 向量 Muls(:4608) 用 1/lead")),
    (4609, ("V_S", "② 三对角化", "k 环内", "K2",     True,  "向量 Muls 写完 A[k,:] -> 标量 SetValue A[k,k+1] (WAR)")),
    (4611, ("S_V", "② 三对角化", "k 环内", "K2",     True,  "标量 SetValue A[k,k+1] -> 向量 Duplicate(:4612) 读")),
    (4618, ("V_S", "② 三对角化", "k 环内", "K2",     True,  "向量 Axpy 连写 Sm[T1] -> 标量 :4621 读 Sm[T1] 求 vty")),
    (4622, ("S_V", "② 三对角化", "k 环内", "K2",     True,  "标量 vty -> 向量 :4624 Axpy 用 -0.5*tau^2*vty")),
    (4626, ("V_S", "② 三对角化", "k 环内", "K2",     True,  "向量 :4623-4625 写完 Sm[T2] -> 标量 :4629 读 Sm[T2]")),
    # ── 相 ② 尾巴 ───────────────────────────────────────────────────────────
    (4634, ("V_S", "② 尾巴",     "k 环外", "ONE",    True,  "k 环向量全部结束 -> 标量 :4635-4637 读 A 对角/次对角")),
    (4640, ("V_S", "② 尾巴",     "k 环外", "ONE",    True,  "守卫 :4641-4642 两条 Muls 读 Sm[DO/EO]")),
    (4643, ("V_S", "② 尾巴",     "k 环外", "ONE",    True,  "守卫 :4648 S_MTE3 之前的向量写 A 落定")),
    # ── parNb==true 专有分支 :4654-4748（n=200 不执行） ────────────────────
    (4661, ("V_S", "④′parNb 支", "parNb 真", "ZERO",  False, "Duplicate 清 A -> 标量 :4662 写单位块")),
    (4664, ("S_V", "④′parNb 支", "parNb 真", "ZERO",  False, "标量写完 dQ/eQ -> 向量 QL 循环")),
    (4728, ("S_V", "④′parNb 支", "parNb 真", "ZERO",  False, "标量回写 Sm[DO/EO] -> 向量")),
    (4732, ("V_S", "④′parNb 支", "parNb 真", "ZERO",  False, "DataCopyPad Z 回 GM 前")),
    # ── 相 ④′ 隐式 QL, parNb==false 分支 :4749-4865 ───────────────────────
    (4751, ("V_S", "④′ 隐式QL", "开头",    "ONE",    True,  "Duplicate 清 A(n*pad) -> 标量 :4752 写单位对角")),
    (4753, ("S_V", "④′ 隐式QL", "开头",    "ONE",    True,  "标量写单位对角 -> 向量 :4764 起整个 QL 环读 A")),
    # ── 相 ⑥ 排序 + Seg5 ───────────────────────────────────────────────────
    (4867, ("V_S", "⑥ 排序+Seg5", "QL 后",  "ONE",    True,  "QL 全部向量结束 -> 标量 :4869 读 Sm[V0/T2]")),
    (4894, ("S_V", "⑥ 排序+Seg5", "swap 内", "NSWAP", True,  "标量换完 w 值 -> 向量 :4895-4897 三交换行")),
    (4898, ("V_S", "⑥ 排序+Seg5", "swap 内", "NSWAP", True,  "向量换完行 -> 标量下一轮读 Sm")),
    (4907, ("V_S", "⑥ 排序+Seg5", "seg5 标量支", "ZERO", False, "M1DN2Seg5Scalar 前的排空（seg5Vec 为真, 不走这条）")),
    # ── 相 ⑤ 回代, parNb==true 分支 :4913-4944（n=200 不执行） ─────────────
    (4928, ("S_V", "⑤ 回代parNb", "parNb 真", "ZERO",  False, "孪生代码: 提 Sm[T1] 的 S_V")),
    (4934, ("V_S", "⑤ 回代parNb", "parNb 真", "ZERO",  False, "孪生代码: 环外 V_S")),
    (4937, ("S_V", "⑤ 回代parNb", "rr 环内", "ZERO",  False, "孪生代码: 逐行 S_V（:4969 的镜像）")),
    (4943, ("V_S", "⑤ 回代parNb", "parNb 真", "ZERO",  False, "孪生代码: 环外 V_S")),
    # ── 相 ⑤ 回代, parNb==false 分支 :4945-4975（n=200 实际走这条） ────────
    (4960, ("S_V", "⑤ 回代",     "k 环内 / rr 环外", "K5",    True, "标量 :4957 读 tau + 向量 :4961 用 Sm[T1]")),
    (4966, ("V_S", "⑤ 回代",     "k 环内 / rr 环外", "K5",    True, "向量 :4962-4964 累加完 Sm[T1] -> 标量 :4968 起")),
    (4969, ("S_V", "⑤ 回代",     "rr 环内 逐行", "NROW",  True, "标量 GetValue(Stg) -> 向量 Axpy 立刻消费")),
    # ── 收尾 ───────────────────────────────────────────────────────────────
    (4976, ("V_S", "⑤ 收尾",     "全函数尾", "ONE",   True,  "向量全部结束 -> 标量 :4977 读 Sm[DO] 写 Wt")),
])
# 被调函数 M1DN2Seg5Vector(:4485-4507)，seg5Vec==true 时由 :4905 调用 —— 运行时执行
SEG5 = OrderedDict([
    (4490, ("S_V", "⑥ Seg5Vec", "函数内", "ONE", True, "进 Seg5 前把向量->标量余量归零")),
    (4495, ("V_S", "⑥ Seg5Vec", "c 环外", "ONE", True, "向量 ReduceSum 写完 RN -> 标量 :4497 读 RN")),
    (4500, ("S_V", "⑥ Seg5Vec", "c 环外", "ONE", True, "标量写 RN 倒数 -> 向量 :4502 Muls 读")),
])
RE_SET_VS = re.compile(r"SetFlag<\s*HardEvent::V_S\s*>")
RE_SET_SV = re.compile(r"SetFlag<\s*HardEvent::S_V\s*>")


def hr(t=""):
    print("\n" + "=" * 100)
    if t:
        print(t)
        print("=" * 100)


def fingerprint(path):
    hr("§0 源码指纹校验")
    raw = open(path, "rb").read()
    md5 = hashlib.md5(raw).hexdigest()
    lines = raw.decode("utf-8", "replace").split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    ok = (len(raw) == EXP_BYTES and len(lines) == EXP_LINES and md5 == EXP_MD5)
    for lbl, got, exp in (("bytes", len(raw), EXP_BYTES), ("lines", len(lines), EXP_LINES),
                          ("md5", md5, EXP_MD5)):
        print(f"  {lbl:<6} = {got}   (期望 {exp})   {'OK' if got == exp else 'MISMATCH'}")
    print(f"  => 行号索引{'可信' if ok else '不可信 —— 禁止引用本文行号'}")
    return lines, ok


def static_table(lines):
    hr("§1 M1DN2Solve 内全部 V_S / S_V 静态站点")
    body = lines[FN_LO - 1:FN_HI]
    got_vs = [FN_LO + i for i, s in enumerate(body) if RE_SET_VS.search(s)]
    got_sv = [FN_LO + i for i, s in enumerate(body) if RE_SET_SV.search(s)]
    print(f"  :{FN_LO}-{FN_HI} 实测 SetFlag<V_S> = {len(got_vs)}, SetFlag<S_V> = {len(got_sv)}"
          f"   任务书给定 16/11 => {'OK' if (len(got_vs), len(got_sv)) == (16, 11) else 'MISMATCH'}")
    all_vs = sum(1 for s in lines if RE_SET_VS.search(s))
    all_sv = sum(1 for s in lines if RE_SET_SV.search(s))
    print(f"  全文件站点数 = {all_vs} V_S / {all_sv} S_V；token 计数(x2) = {2*all_vs} / {2*all_sv}"
          f"  => 任务书的 124/110 是 token 口径，站点数是 62/55")
    # 一致性: SITES 表必须与实测逐行吻合
    mine = set(SITES)
    assert mine == set(got_vs) | set(got_sv), (sorted(mine ^ (set(got_vs) | set(got_sv))))
    for ln, rec in SITES.items():
        assert rec[0] == ("S_V" if ln in got_sv else "V_S"), ln
    print(f"  站点表与实测逐行吻合: {len(SITES)} 个 site 全部匹配 (断言通过)")
    print()
    hdr = (f"  {'行号':>5} {'类':>4} {'相':<12} {'位置':<18} {'轮数键':>6} {'执行':>4}  说明")
    print(hdr)
    print("  " + "-" * (len(hdr) + 40))
    for ln, (kind, ph, pos, key, ex, note) in SITES.items():
        print(f"  {ln:>5} {kind:>4} {ph:<12} {pos:<18} {key:>6} {'是' if ex else '否':>4}  {note}")
    print("  " + "-" * (len(hdr) + 40))
    nv = sum(1 for r in SITES.values() if r[0] == "V_S")
    ns = sum(1 for r in SITES.values() if r[0] == "S_V")
    ev = sum(1 for r in SITES.values() if r[4] and r[0] == "V_S")
    es = sum(1 for r in SITES.values() if r[4] and r[0] == "S_V")
    print(f"  本体合计 V_S {nv} / S_V {ns}；其中运行时执行 V_S {ev} / S_V {es}；"
          f"死码 V_S {nv-ev} / S_V {ns-es}")
    print()
    print("  ── 被调函数 M1DN2Seg5Vector(:4485-4507) 内的站点（seg5Vec==true ⇒ :4905 调用 ⇒ 执行）")
    for ln, (kind, ph, pos, key, ex, note) in SEG5.items():
        print(f"  {ln:>5} {kind:>4} {ph:<12} {pos:<18} {key:>6} {'是' if ex else '否':>4}  {note}")
    return got_vs, got_sv


def runtime_counts(n=N):
    hr("§2 运行时次数推导（n=200, nSub=1 ⇒ parQ=false ⇒ parNb=false）")
    K2 = n - 2
    K5 = n - 2
    TILE = 12                                  # kN200UbRows = 12 (:4406)
    tiles = (K5 + TILE - 1) // TILE
    NROW = sum(n - k - 1 for k in range(0, n - 2))
    assert NROW == n * (n - 1) // 2 - 1
    Hn = sum(1.0 / i for i in range(1, n + 1))
    NSWAP = n - Hn
    print(f"  K2   (相② k 环轮数, :4586 k+2<n)          = n-2                     = {K2}")
    print(f"  K5   (相⑤ k 环轮数)                        = n-2                     = {K5}")
    print(f"  tiles(相⑤ UB 分块, kN200UbRows=12)         = ceil((n-2)/12)          = {tiles}")
    print(f"  NROW (相⑤ rr 环总行数)                     = Sum_(k=0)^(n-3)(n-k-1)  = {NROW}")
    print(f"                                              = n(n-1)/2 - 1           = {n*(n-1)//2 - 1}")
    print(f"  NSWAP(相⑥ 换行次数)                        = n - H_n (随机输入期望)  = {NSWAP:.2f}  [区间 0..{n}]")
    print()
    keyval = {"K2": K2, "K5": K5, "NROW": NROW, "NSWAP": NSWAP, "ONE": 1.0, "ZERO": 0.0}
    per = OrderedDict((ln, keyval[r[3]]) for ln, r in SITES.items())
    per.update({ln: keyval[r[3]] for ln, r in SEG5.items()})
    VS = sum(per[ln] for ln, r in SITES.items() if r[0] == "V_S" and r[4]) \
        + sum(per[ln] for ln, r in SEG5.items() if r[0] == "V_S" and r[4])
    SV = sum(per[ln] for ln, r in SITES.items() if r[0] == "S_V" and r[4]) \
        + sum(per[ln] for ln, r in SEG5.items() if r[0] == "S_V" and r[4])
    for title, kind in (("V_S", "V_S"), ("S_V", "S_V")):
        print(f"  ── {title} 运行时分解 " + "─" * 70)
        for ln, r in list(SITES.items()) + list(SEG5.items()):
            if r[0] != kind or not r[4]:
                continue
            print(f"    :{ln:<5} {r[1]:<12} x {per[ln]:>10.1f}  ({r[3]})")
        tot = VS if kind == "V_S" else SV
        print(f"    {title + ' 运行时合计':<28} = {tot:>10.1f} 次")
    print()
    print(f"  静态 16 V_S : 11 S_V = 1.45 : 1")
    print(f"  运行时 {VS:.0f} V_S : {SV:.0f} S_V = 1 : {SV/VS:.1f}   <======== 反转 {SV/VS:.0f}x")
    print()
    print("  ⚠ 前提 1: :4596 if (xn==0.0f) continue —— laplacian/1-2-1 Toeplitz 输入 xn≡0,")
    print("            相② 的 3V_S+3S_V 全部被跳过 ⇒ 上表 K2 项归零（见 §7 未证实项 U2）")
    print("  ⚠ 前提 2: :4958 if (tk==0.0f) continue —— 理论上 tau=(beta-x0)/beta≠0, 视为不触发")
    print("  ⚠ 前提 3: :4912 parNb==false ⇒ :4928/:4934/:4937/:4943 与 :4661/:4664/:4728/:4732 全为死码")
    return dict(VS=VS, SV=SV, K2=K2, K5=K5, NROW=NROW, NSWAP=NSWAP, tiles=tiles,
                per=per, keyval=keyval)


def score_of(r):
    """榜面格面分：score = 100 / (1 + log_1.5 r)  （N200_16X_GAP §5.1 逐字）"""
    import math
    return 100.0 / (1.0 + math.log(r) / math.log(1.5))


R_BASE = 16.610          # [实测] c6 格 r（c12 = 16.816）


def score_gain(delta_frac):
    """总时间降 delta_frac 后的总分增益（两格 /12）"""
    r_new = R_BASE * (1.0 - delta_frac)
    return 2.0 * (score_of(r_new) - score_of(R_BASE)) / 12.0, r_new


SCEN = OrderedDict([
    ("A_官方模型", (18.0, 2.0,
        "PTO 成本模型: set_flag+wait_flag 各 1 拍 = 2 拍/对; V_S 另加 PIPE_V 排空 16 拍"
        "(仅当向量队列非空); S_V 的 srcPipe=S, 标量无 deferred tail ⇒ +0")),
    ("B_沿用353", (352.8, 2.0,
        "V_S 沿用 n<=64 aLine 路反解 0.196 榜面单位/对 x 1800 = 352.8 拍(混合口径); S_V 仍按模型 2 拍")),
    ("C_上界", (1015.0, 18.0,
        "V_S 取 FLAG_PRICE_LIT §4.3 上界 1015 拍; S_V 取同文浅队列口径 18 拍 = 2 const + 16 残值(刻意给 S_V 最贵)")),
])


def pricing(rc):
    hr("§3/§4 重算：同步 vs 其余")
    VS, SV = rc["VS"], rc["SV"]
    print(f"  分母 T        = {T_TOTAL:,} 拍   [实测]  (12 499.16 榜面单位 x 1800)")
    print(f"  矢量指令 V    = {V_INSTR:,} 条 ⇒ T/V = {T_TOTAL/V_INSTR:.2f} 拍/条  <-- 榜面『78』")
    print(f"  纯 ALU 地板   = V x {LANES_CYC} = {V_INSTR*LANES_CYC:,} 拍 = "
          f"{V_INSTR*LANES_CYC/T_TOTAL*100:.1f}%   (榜首 4.7 拍/条 那一档)")
    print()
    hdr = (f"  {'情景':<12} {'V_S':>5} {'S_V':>5} {'V_S 拍':>10} {'S_V 拍':>9} {'同步拍':>11} "
           f"{'占比':>7} {'拍/条':>6} {'未解释拍':>11} {'未解释%':>7}")
    print(hdr)
    print("  " + "-" * (len(hdr) + 8))
    rows = []
    for name, (pv, ps, _) in SCEN.items():
        sync = VS * pv + SV * ps
        r = dict(name=name, pv=pv, ps=ps, vs_cyc=VS * pv, sv_cyc=SV * ps, sync=sync,
                 frac=sync / T_TOTAL, per_instr=sync / V_INSTR,
                 unexplained=T_TOTAL - sync - V_INSTR * LANES_CYC)
        r["unexp_frac"] = r["unexplained"] / T_TOTAL
        rows.append(r)
        print(f"  {name:<12} {pv:>5.0f} {ps:>5.0f} {r['vs_cyc']:>10,.0f} {r['sv_cyc']:>9,.0f} "
              f"{r['sync']:>11,.0f} {r['frac']*100:>6.2f}% {r['per_instr']:>6.2f} "
              f"{r['unexplained']:>11,.0f} {r['unexp_frac']*100:>6.1f}%")
    print()
    print("  ── 旧的错口径（作废）")
    old = 19899 * 352.8
    print(f"     19 899 对 x 352.8 拍 = {old:,.0f} 拍 = {old/T_TOTAL*100:.1f}%   ⇒ 错误 2 处:")
    print(f"       ① 19 899 是 S_V 的次数(:4969, 在 rr 环内), 不是 V_S 的次数(:4966, 在环外)")
    print(f"       ② 352.8 是从 n<=64 路『每步 3 对』混合反解的单价(3 对 x 352.8 = 1058 拍/步),")
    print(f"          本身不是纯 V_S 价; 拿它乘 S_V 的次数 = 量纲错配")
    print(f"     真 V_S 次数只有 {VS:.0f}; 真 S_V 次数 {SV:.0f}, 按 S_V 定价(B 档) = "
          f"{SV*2.0:,.0f} 拍 = {SV*2.0/T_TOTAL*100:.2f}%")
    print(f"     附: 旧口径只数了 :4969 一处 = 19 899, 占真 S_V 总数 {19899/SV*100:.1f}%；"
          f"漏了另外 6 个 S_V 站点共 {SV-19899:.0f} 次")
    print(f"     附: 若把 993 次 V_S 与 {SV:.0f} 次 S_V 全按 353 拍算 "
          f"= {(VS+SV)*352.8:,.0f} 拍 = {(VS+SV)*352.8/T_TOTAL*100:.1f}%"
          f"  <-- 比 31.2% 还大, 说明『单位价套错对象』不是唯一问题")
    print()
    print("  ── 78 拍/条的分解（每格）" + "─" * 48)
    print(f"  {'情景':<12} {'同步 拍/条':>10} {'未解释 拍/条':>13} {'同步占 78':>10}")
    print("  " + "-" * 50)
    for r in rows:
        print(f"  {r['name']:<12} {r['per_instr']:>10.2f} {78.15-r['per_instr']:>13.2f} "
              f"{r['per_instr']/78.15*100:>9.2f}%")
    print()
    print("  ── 总分口径（score = 100/(1+log_1.5 r)，两格/12; r 基线 16.610）")
    print(f"  {'情景':<12} {'消掉全部同步后 r':>16} {'格面分':>8} {'总分增益':>10}")
    print("  " + "-" * 52)
    for r in rows:
        g, rn = score_gain(r["frac"])
        print(f"  {r['name']:<12} {rn:>16.2f} {score_of(rn):>8.2f} {g:>+10.3f}")
    print()
    print("  ── 站点级成本榜（B 档 353/2，只列前 8）" + "─" * 40)
    contrib = []
    for ln, cnt in rc["per"].items():
        if cnt <= 0:
            continue
        kind = SITES[ln][0] if ln in SITES else SEG5[ln][0]
        p = 352.8 if kind == "V_S" else 2.0
        contrib.append((cnt * p, ln, kind, cnt, p))
    contrib.sort(reverse=True)
    for c, ln, kind, cnt, p in contrib[:8]:
        ph = SITES[ln][1] if ln in SITES else SEG5[ln][1]
        print(f"    :{ln:<5} {kind} x{cnt:>9.1f} x {p:>6.1f} = {c:>11,.0f} 拍  ({ph})")
    return rows


COLS = ["aiv_time(us)", "aiv_total_cycles", "aiv_vec_time(us)",
        "aiv_scalar_time(us)", "aiv_scalar_stall_by_ub_time(us)",
        "aiv_scalar_vector_stall_time(us)", "aiv_scalar_wait_time(us)",
        "aiv_scalar_wait_ib_time(us)", "aiv_icache_miss_rate"]


def csv_calib(root):
    hr("§3b 910B 真机 CSV 校准（★ 全部非 eigh 算子，只能定量级）")
    files = sorted(glob.glob(os.path.join(root, "**", "*PipeUtilization*.csv"), recursive=True))
    if not files:
        print("  [查不到]")
        return
    agg = []
    for f in files:
        try:
            with open(f, "r", encoding="utf-8", errors="replace") as fh:
                rd = _csv.DictReader(fh)
                fn = [c.strip() for c in (rd.fieldnames or [])]
                tot = {c: 0.0 for c in COLS}
                nrow = 0
                for row in rd:
                    row = {(k or "").strip(): v for k, v in row.items()}

                    def g(c):
                        try:
                            return float((row.get(c) or "").strip())
                        except Exception:
                            return 0.0
                    if g("aiv_total_cycles") <= 0:
                        continue
                    for c in COLS:
                        if c == "aiv_icache_miss_rate":
                            tot[c] += g(c) * g("aiv_total_cycles")
                        else:
                            tot[c] += g(c)
                    nrow += 1
        except Exception as e:
            print(f"  skip {os.path.basename(f)}: {e}")
            continue
        if nrow and tot["aiv_total_cycles"] > 0:
            agg.append((os.path.basename(f), nrow, tot))
    if not agg:
        print("  [查不到] 无可用 AIV 行")
        return
    print(f"  PipeUtilization 文件 {len(agg)} 个（blockDim>1 时对 block 求和）")
    print()
    h = (f"  {'文件':<50} {'行':>4} {'MHz':>6} {'wait%':>6} {'waitIB%':>7} {'ubStall%':>8} "
         f"{'vecStall%':>9} {'icacheMiss%':>11} {'vec%':>6} {'scalar%':>7}")
    print(h)
    print("  " + "-" * (len(h) + 6))
    for name, nrow, t in agg:
        cyc, us = t["aiv_total_cycles"], t["aiv_time(us)"]
        if us <= 0:
            continue
        fM = cyc / us
        p = lambda c: (t[c] * fM / cyc * 100) if cyc else 0.0
        print(f"  {name[:50]:<50} {nrow:>4} {fM:>6.0f} {p('aiv_scalar_wait_time(us)'):>6.2f} "
              f"{p('aiv_scalar_wait_ib_time(us)'):>7.2f} {p('aiv_scalar_stall_by_ub_time(us)'):>8.2f} "
              f"{p('aiv_scalar_vector_stall_time(us)'):>9.2f} {t['aiv_icache_miss_rate']/max(cyc,1)*100:>11.3f} "
              f"{p('aiv_vec_time(us)'):>6.1f} {p('aiv_scalar_time(us)'):>7.2f}")
    print()
    tc = sum(t["aiv_total_cycles"] for _, _, t in agg)

    def pct(t, c):
        cyc, us = t["aiv_total_cycles"], t["aiv_time(us)"]
        return (t[c] * (cyc / us) / cyc * 100) if us > 0 and cyc else 0.0

    w = [pct(t, "aiv_scalar_wait_time(us)") for _, _, t in agg]
    lo, hi = min(w), max(w)
    def S(c):
        return sum(t[c] * (t["aiv_total_cycles"] / t["aiv_time(us)"])
                   for _, _, t in agg if t["aiv_time(us)"] > 0)
    print(f"  合计 {tc:,.0f} 拍:")
    print(f"    aiv_scalar_wait_time    (标量等 WaitFlag) = {S('aiv_scalar_wait_time(us)'):>12,.0f} 拍 = {S('aiv_scalar_wait_time(us)')/tc*100:>6.2f}%")
    print(f"    aiv_scalar_wait_ib_time (等 ICache)         = {S('aiv_scalar_wait_ib_time(us)'):>12,.0f} 拍 = {S('aiv_scalar_wait_ib_time(us)')/tc*100:>6.2f}%")
    print(f"    aiv_scalar_stall_by_ub  (被 UB 阻塞)        = {S('aiv_scalar_stall_by_ub_time(us)'):>12,.0f} 拍 = {S('aiv_scalar_stall_by_ub_time(us)')/tc*100:>6.2f}%")
    print(f"    aiv_vec_time            (向量忙)            = {S('aiv_vec_time(us)'):>12,.0f} 拍 = {S('aiv_vec_time(us)')/tc*100:>6.2f}%")
    print()
    print(f"  ⇒ 真机 910B 内核里『标量被 WaitFlag 阻塞』区间 = {lo:.2f}% ~ {hi:.2f}% (合计 {S('aiv_scalar_wait_time(us)')/tc*100:.2f}%)。")
    print("    ⇒ 单次 WaitFlag 值几百拍在物理上完全可能（支持 353 拍/对 不是天价）；")
    print("    ⇒ 但那些内核的 V_S 次数极多，而 n=200 的 V_S 只有 993 次 ⇒ 与我们这格的份额无关。")
    print("    ⇒ 这些 CSV 不是 eigh，只能定量级，不能定 eigh 的值。")


def scalar_census(n):
    """相内纯标量环的读次数普查（M3）：逐环求和，与 220 000 交叉验证。"""
    hr("§5 M3 标量读普查（纯标量环，零向量工作的那部分）")
    NROW = n * (n - 1) // 2 - 1          # 相⑤ rr 环
    K5 = n - 2
    rows = [
        ("① 对称化填充      :4577-4583", n * (n + 1) // 2, 1, "GetValue x1 / SetValue x2"),
        ("② 归约 l 环       :4590-4593", sum(1 for k in range(0, n - 2) for _ in range(k + 2, n)), 1, "GetValue x1"),
        ("② QL 预累加 c 环  :4614-4617", sum(1 for k in range(0, n - 2) for _ in range(k + 2, n)), 1, "GetValue x1 + Axpy"),
        ("② vty 环          :4620-4621", NROW, 2, "GetValue x2"),
        ("② w 更新 i 环     :4627-4632", NROW, 2, "GetValue x2 + Axpy x2"),
        ("⑥ Rayleigh        :4869-4882", n + n + sum(n - 1 for _ in range(n)), 1,
         "GetValue x1（:4869 那个 q 环是 x2）"),
        ("⑥ 选择排序        :4884-4900", n + n * (n - 1) // 2, 1, "GetValue x1"),
    ]
    print(f"  {'环':<28} {'迭代数':>9} {'读/迭代':>7} {'读次数':>10}  说明")
    print("  " + "-" * 84)
    tot = 0
    for name, it, per, note in rows:
        tot += it * per
        print(f"  {name:<28} {it:>9,} {per:>7} {it*per:>10,}  {note}")
    print("  " + "-" * 84)
    tot += n            # :4869 的 q 环每次 2 读, 上表按 1 读计 ⇒ 补 n
    print(f"  {'纯标量环合计':<28} {'':>9} {'':>7} {tot:>10,}   (:4869 的 q 环 2 读, 已补 +n)")
    print()
    print(f"  任务书给的『标量 UB 访问 ≈220 000』口径核对:")
    print(f"    纯标量环读            = {tot:>10,}")
    print(f"    相⑤ 两段 rr 环读      = {NROW-K5 + NROW:>10,}   (:4963 + :4968)")
    allreads = tot + (NROW - K5) + NROW
    print(f"    全部读                = {allreads:>10,}   <-- 与 220 000 差 {(allreads/220000-1)*100:+.1f}%")
    writes = n * (n + 1) // 2 * 2 + K5 + n + 2 * int(n - 5.878) + n
    print(f"    全部读 + 写           = {allreads + writes:>10,}   (写约 {writes:,})")
    print()
    print(f"  M3 账单（读 {tot:,} 次 x 18~44 拍）= {tot*18:,.0f} ~ {tot*44:,.0f} 拍 "
          f"= {tot*18/T_TOTAL*100:.1f}% ~ {tot*44/T_TOTAL*100:.1f}% of T")


def hoist_value(rc):
    hr("§6 把 :4969 的逐行 S_V 提到 k 层外 —— 新估值")
    NROW, K5 = rc["NROW"], rc["K5"]
    print(f"  提层后可省的 S_V 对数 = NROW - K5 = {NROW} - {K5} = {NROW-K5}")
    print()
    print(f"  {'情景':<12} {'S_V 拍/对':>10} {'省下拍':>11} {'占 T':>7} {'提速':>7} {'总分增益':>9} {'r':>7}")
    print("  " + "-" * 70)
    for name, (pv, ps, _) in SCEN.items():
        saved = (NROW - K5) * ps
        g, rn = score_gain(saved / T_TOTAL)
        print(f"  {name:<12} {ps:>10.1f} {saved:>11,.0f} {saved/T_TOTAL*100:>6.2f}% "
              f"{T_TOTAL/(T_TOTAL-saved):>6.3f}x {g:>+9.3f} {rn:>7.2f}")
    print()
    print("  ⚠ 提层 ≠ 消掉: 提到 k 层外后仍剩 K5 = %d 对 S_V (每 k 一对)。" % K5)
    print("     要真消掉必须『不用标量读 Stg』⇒ 换向量侧数据流（文档 §6.3）")
    print()
    print("  ── 若 S_V 的 flag 本身≈0，剩下的代价是串行化：相⑤ 两段 rr 环都是『标量读→立刻消费』")
    tot_rows = NROW + (NROW - K5)
    print(f"     两段 rr 环合计 {tot_rows:,} 次标量 UB 读（:4963 的 {NROW-K5:,} + :4968 的 {NROW:,}）")
    print(f"     {'标量读延迟':>12} {'相⑤ 串行账单':>14} {'占 T':>7} {'提速上限':>9}")
    print("     " + "-" * 46)
    for lat in (10, 20, 30, 44):
        t = tot_rows * lat
        g, rn = score_gain(t / T_TOTAL)
        print(f"     {lat:>12} {t:>14,.0f} {t/T_TOTAL*100:>6.2f}% {T_TOTAL/(T_TOTAL-t):>8.3f}x "
              f"{g:>+9.3f} {rn:>7.2f}")
    print()
    print("  ── 对照：旧估值 +0.4~0.6 反解出的隐含提速")
    import math
    for target in (0.40, 0.50, 0.60):
        lo, hi = 1.0, 3.0
        for _ in range(80):
            mid = (lo + hi) / 2
            if 2.0 * (score_of(R_BASE / mid) - score_of(R_BASE)) / 12.0 < target:
                lo = mid
            else:
                hi = mid
        print(f"     +{target:.2f} 总分 ⇒ 需要 {mid:.2f}x 提速 (r {R_BASE:.2f} -> {R_BASE/mid:.2f})"
              f" ⇒ 需消掉总时间的 {(1-1/mid)*100:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEF_SRC)
    ap.add_argument("--csv", default=DEF_CSV)
    a = ap.parse_args()
    lines, ok = fingerprint(a.src)
    if not ok:
        print("\n!! 指纹不符, 行号不可信, 停止。")
        sys.exit(2)
    static_table(lines)
    rc = runtime_counts(N)
    pricing(rc)
    hoist_value(rc)
    scalar_census(N)
    if os.path.isdir(a.csv):
        csv_calib(a.csv)
    print("\n完成。")
