#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_timing.py — eigh 大 n 路径耗时分解（两种证据都支持）

模式 A（直接，需真机 + runner）：
    --probe <log>        解析 kernel 打的 [EIGHTIME] 行，给出七段占比 + 利用率 + 自检
模式 B（间接，只需平台提交）：
    --ablation <json>    给出一串「早退到不同阶段」的实测时间，算相邻差 = 该段成本

判读规则写死在 VERDICT 里，与
`eigh/versions/20261021-timing-probe/NOTE.md` §五 一致 —— 防事后改口。

用法:
    python analyze_timing.py --probe timing.log
    python analyze_timing.py --probe timing.log --json
    python analyze_timing.py --ablation abl.json
    python analyze_timing.py --selftest
"""

import argparse
import json
import re
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── 七段定义（顺序 = 探针打印顺序）────────────────────────────────────────
PHASES = ["load", "tri", "dst", "wout", "btr", "mgs", "store"]
PH_CN = {
    "load":  "A载入+布局",
    "tri":   "三对角化",
    "dst":   "dstedc数值链",
    "wout":  "W导出",
    "btr":   "回溯(O(n^3)GM)",
    "mgs":   "重正交MGS",
    "store": "写回w+V",
}

# 判读阈值（NOTE.md §五）
T_SINGLE = 50.0     # 单段 ≥50% ⇒ 有主攻点
T_PAIR_LO, T_PAIR_HI = 30.0, 50.0
T_PAIR_SUM = 70.0   # 两段合计 ≥70% ⇒ 双主攻点
T_DISPERSED = 35.0  # 最大段 <35% ⇒ 无单段可贡献 2x
T_GAP = 10.0        # gap > tot 的 10% ⇒ 探针失真

RE_LINE = re.compile(
    r"\[EIGHTIME\]\s+n=(\d+)\s+b=(-?\d+)\s+blk=(-?\d+)"
    + "".join(rf"\s+{p}=(-?\d+)" for p in PHASES)
    + r"\s+tot=(-?\d+)\s+gap=(-?\d+)"
)


# ── 解析 ────────────────────────────────────────────────────────────────────
def parse_probe(text):
    """返回 [{n,b,blk,load,...,store,tot,gap}, ...]"""
    recs = []
    for line in text.splitlines():
        m = RE_LINE.search(line)
        if not m:
            continue
        v = m.groups()
        r = {"n": int(v[0]), "b": int(v[1]), "blk": int(v[2])}
        for i, p in enumerate(PHASES):
            r[p] = int(v[3 + i])
        r["tot"] = int(v[3 + len(PHASES)])
        r["gap"] = int(v[4 + len(PHASES)])
        recs.append(r)
    return recs


def kc(v):
    """kcycle → 人类可读（假定 1.8 GHz；只用于给量级，不参与判读）"""
    cyc = v * 1000.0
    s = cyc / 1.8e9
    if s >= 1.0:
        return f"{s:.2f} s"
    if s >= 1e-3:
        return f"{s*1e3:.1f} ms"
    return f"{s*1e6:.0f} us"


def verdict_pct(pct, maxgap_pct):
    """按 NOTE.md §五 的规则给判读，返回 (结论, 下一步)"""
    if maxgap_pct > T_GAP:
        return "探针失真", "先修探针（gap 过大），不下结论"
    ordered = sorted(pct.items(), key=lambda kv: -kv[1])
    top1 = ordered[0]
    top2 = ordered[1] if len(ordered) > 1 else ("", 0.0)
    if top1[1] >= T_SINGLE:
        return (f"有主攻点：{PH_CN[top1[0]]} 占 {top1[1]:.1f}%",
                "针对该段开单变量实验（先算它的理论上限是否能给 2x）")
    if T_PAIR_LO <= top1[1] < T_PAIR_HI and (top1[1] + top2[1]) >= T_PAIR_SUM:
        return (f"双主攻点：{PH_CN[top1[0]]} {top1[1]:.1f}% + {PH_CN[top2[0]]} {top2[1]:.1f}%",
                f"先做较便宜的一段（{PH_CN[top2[0]] if top2[1] < top1[1] else PH_CN[top1[0]]}）探路")
    if top1[1] < T_DISPERSED:
        return (f"分散：最大段仅 {top1[1]:.1f}%",
                "无单段可贡献 2x ⇒ 按预案重新评估 eigh 是否继续投入")
    return (f"中等集中：{PH_CN[top1[0]]} {top1[1]:.1f}%",
            "单段不足 50%、两段不足 70% ⇒ 需组合优化，先估组合上限")


# ── 模式 A：探针 ────────────────────────────────────────────────────────────
def report_probe(recs, as_json=False, cores=None):
    if not recs:
        print("❌ 没有解析到任何 [EIGHTIME] 行。")
        print("   可能原因：① 走的是 n<=50 分支（无探针）② PRINTF 未回传 ③ kernel 没跑到")
        return 1

    by_n = {}
    for r in recs:
        by_n.setdefault(r["n"], []).append(r)

    out = {"cases": {}, "verdict": None}
    print("=" * 84)
    print("eigh 耗时分解（探针直读）")
    print("=" * 84)

    for n in sorted(by_n):
        rows = by_n[n]
        # 每核累加（一核多批是常态：b += blkNum）
        per_blk = {}
        for r in rows:
            d = per_blk.setdefault(r["blk"], {p: 0 for p in PHASES})
            for p in PHASES:
                d[p] += r[p]
            d.setdefault("tot", 0)
            d["tot"] += r["tot"]
        wall = max(d["tot"] for d in per_blk.values())
        nblk = len(per_blk)
        sum_all = sum(d["tot"] for d in per_blk.values())
        launched = cores if cores else nblk

        # 取整核（wall 决定者）的相位构成 —— 这才是「单 case 墙钟」的真实构成
        hot = max(per_blk.values(), key=lambda d: d["tot"])
        ph = {p: hot[p] for p in PHASES}
        tot = hot["tot"]
        gap = tot - sum(ph.values())
        gap_pct = 100.0 * gap / tot if tot else 0.0
        pct = {p: (100.0 * v / tot if tot else 0.0) for p, v in ph.items()}

        util = (100.0 * sum_all / (wall * launched)) if wall and launched else 0.0

        print(f"\n── n={n} ──  {len(rows)} 行 / {nblk} 核有输出 / 每核最多 "
              f"{max(sum(1 for r in rows if r['blk'] == b) for b in per_blk)} 批")
        print(f"   单 case 墙钟 ≈ {wall} kcycle  ({kc(wall)})   ← 取最慢核")
        print(f"   核利用率 {util:.1f}%"
              f"（各核总工作 / (墙钟×{launched} 核)；低 = 批数少于核数、多核闲置）")
        print(f"   {'段':<16}{'kcycle':>10}{'占比':>9}   条形")
        print("   " + "-" * 62)
        for p in sorted(PHASES, key=lambda x: -ph[x]):
            bar = "#" * int(pct[p] / 2)
            print(f"   {PH_CN[p]:<16}{ph[p]:>10}{pct[p]:>8.1f}%   {bar}")
        print("   " + "-" * 62)
        print(f"   {'合计':<16}{tot:>10}{100.0:>8.1f}%")
        # gap 在真实数据里恒 ≥0（= (t0-cyc1)+(cyc2-t4)，见 NOTE.md §四）；
        # 负数只可能是数据拼接错误（如各段取自不同核/不同批），必须报警而不是放过。
        if gap < 0:
            gflag = "⚠ 负数 ⇒ 数据不自洽（各段应来自同一核同一批）"
        elif gap_pct > T_GAP:
            gflag = "⚠ 探针失真（gap 过大，有未覆盖区间）"
        else:
            gflag = "✅"
        print(f"   {'gap(残差)':<16}{gap:>10}{gap_pct:>8.1f}%   {gflag}")

        v, step = verdict_pct(pct, gap_pct)
        print(f"\n   判读：{v}")
        print(f"   下一步：{step}")

        out["cases"][n] = {
            "rows": len(rows), "cores_with_output": nblk, "cores_launched": launched,
            "wall_kcycle": wall,
            "utilization_pct": round(util, 2),
            "phases_kcycle": ph, "phases_pct": {k: round(x, 2) for k, x in pct.items()},
            "gap_pct": round(gap_pct, 2),
            "verdict": v, "next_step": step,
        }

    # 全局判读用最大的 n（= 主战场）
    nbig = max(by_n)
    out["verdict"] = out["cases"][nbig]["verdict"]
    print("\n" + "=" * 84)
    print(f"总体判读（按最大的 n={nbig}）：{out['verdict']}")
    print("=" * 84)

    if as_json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


# ── 模式 B：消融 ────────────────────────────────────────────────────────────
ABL_CN = {
    "A0": "入口即返（只有 guard + 布局）",
    "A1": "A 载入后返",
    "A2": "三对角化后返",
    "A3": "dstedc 数值链后返",
    "A4": "回溯后返",
    "A5": "重正交后返（不写回）",
    "A6": "完整（含写回）",
}


def report_ablation(m, as_json=False):
    """m = {label: time}，label 按 A0..A6 顺序。time 单位任意（只取差与占比）。"""
    keys = sorted(m)
    if len(keys) < 2:
        print("❌ 消融至少需要 2 个点。")
        return 1

    print("=" * 84)
    print("eigh 耗时分解（消融时间差）")
    print("=" * 84)
    print(f"   {'阶段':<12}{'本次新增':>12}{'累计':>12}{'段占比':>10}   说明")
    print("   " + "-" * 74)

    base = m[keys[0]]
    total = m[keys[-1]] - base
    prev = base
    segs = {}
    for k in keys[1:]:
        d = m[k] - prev
        segs[k] = d
        pct = (100.0 * d / total) if total else 0.0
        bar = "#" * int(pct / 2)
        print(f"   {k:<12}{d:>12}{m[k]-base:>12}{pct:>9.1f}%   {ABL_CN.get(k, '')} {bar}")
        prev = m[k]
    print("   " + "-" * 74)
    print(f"   全量区间 = {total}（A0 基线 {base} 已扣除）")

    # 把消融段映射到七段命名，复用同一套判读
    mapping = {
        "A1": "load", "A2": "tri", "A3": "dst", "A4": "btr",
        "A5": "mgs", "A6": "store",
    }
    pct = {}
    for k, v in segs.items():
        p = mapping.get(k)
        if p and total:
            pct[p] = pct.get(p, 0.0) + 100.0 * v / total
    if total:
        pct["wout"] = max(0.0, 100.0 - sum(pct.values()))

    v, step = verdict_pct(pct, 0.0)
    print(f"\n   判读：{v}")
    print(f"   下一步：{step}")
    print("\n   ⚠ 消融法的固有局限：每段的时间里含「该段之后本可并行/被优化掉」的部分，")
    print("     且早退会让编译器删掉后续代码 ⇒ 段占比可能系统性偏大/偏小。只做排序用，")
    print("     绝对值以探针直读为准。")

    if as_json:
        print(json.dumps({"segments": segs, "total": total,
                          "phases_pct": {k: round(x, 2) for k, x in pct.items()},
                          "verdict": v, "next_step": step},
                         ensure_ascii=False, indent=2))
    return 0


# ── 自检 ────────────────────────────────────────────────────────────────────
def selftest():
    print("=== selftest ===")
    # 构造：回溯占 60%，其余分散；两核各 1 批
    log = (
        "[EIGHTIME] n=256 b=0 blk=0 load=100 tri=200 dst=150 wout=5 btr=600 mgs=30 store=15 tot=1100 gap=0\n"
        "[EIGHTIME] n=256 b=1 blk=1 load=100 tri=200 dst=150 wout=5 btr=600 mgs=30 store=15 tot=1100 gap=0\n"
        "[EIGHTIME] garbage line should be ignored\n"
        "[EIGHTIME] n=64 b=0 blk=0 load=10 tri=20 dst=15 wout=1 btr=30 mgs=3 store=2 tot=81 gap=0\n"
    )
    recs = parse_probe(log)
    assert len(recs) == 3, f"parse ok? got {len(recs)}"
    assert recs[0]["n"] == 256 and recs[0]["btr"] == 600 and recs[0]["gap"] == 0
    assert recs[2]["n"] == 64
    print(f"  parse: {len(recs)} recs ✓")

    rc = report_probe(recs, cores=2)
    assert rc == 0
    # 回溯 600/1100 = 54.5% ⇒ 应判「有主攻点」
    pct = {"btr": 600 / 1100 * 100}
    v, _ = verdict_pct(pct, 0.0)
    assert "有主攻点" in v, v
    print(f"  verdict(60%) ✓ -> {v}")

    # 分散场景
    v2, s2 = verdict_pct({"load": 20, "tri": 20, "dst": 20, "btr": 20, "mgs": 10, "store": 10}, 0.0)
    assert "分散" in v2, v2
    print(f"  verdict(分散) ✓ -> {v2}")

    # gap 过大
    v3, _ = verdict_pct({"btr": 60}, 15.0)
    assert "失真" in v3, v3
    print(f"  verdict(gap 15%) ✓ -> {v3}")

    print("\n=== 消融模式 ===")
    report_ablation({"A0": 100, "A1": 900, "A2": 1900, "A3": 3000,
                     "A4": 7000, "A5": 7200, "A6": 7400})
    print("\n✅ selftest 全部通过")
    return 0


def main():
    ap = argparse.ArgumentParser(description="eigh 耗时分解分析")
    ap.add_argument("--probe", help="含 [EIGHTIME] 行的日志文件（- 表示 stdin）")
    ap.add_argument("--ablation", help='JSON: {"A0":t0,"A1":t1,...}')
    ap.add_argument("--cores", type=int, default=None,
                    help="kernel 实际启动的核数（host SetBlockDim）；用于算核利用率。"
                         "缺省 = 有输出的核数（会高估利用率）")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        return selftest()
    if a.probe:
        text = sys.stdin.read() if a.probe == "-" else open(a.probe, encoding="utf-8", errors="replace").read()
        return report_probe(parse_probe(text), as_json=a.json, cores=a.cores)
    if a.ablation:
        return report_ablation(json.load(open(a.ablation, encoding="utf-8")), as_json=a.json)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
