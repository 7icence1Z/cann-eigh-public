#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""score_model.py — 用公开榜单反推的评分拟合做决策（零成本、零提交、零额度）

数据源: cann-eigh/docs/CANNJudge-10题目标与评分反推-20261019.md §二
    eigh  score ≈ -32.55*log10(t_ms) + 171.70    (n=13, top60 中 Pass 且 score>0 的样本)
    lstsq score ≈ -18.04*log10(t_ms) + 81.66     (n=15)

口径（重要，别混）:
    t_ms  = **avgT**（12 个 case 的平均耗时），不是整批时间
    整批时间 = avgT * 12
    平台 score 需 **12/12 Pass** 才非 0；未全 Pass 时 score = 0（pr 均分是另一个指标）

用法:
    python score_model.py --table                    # 两题 score-vs-time 曲线
    python score_model.py --op lstsq --t 46.3        # 给定 avgT(s) 算分
    python score_model.py --op eigh --target 50      # 给定目标分算需要的 avgT
    python score_model.py --decide                   # 当前状态决策分析（默认）
    python score_model.py --decide --json
"""

import argparse
import json
import math
import sys

# Windows 控制台默认 GBK，装不下 ⇒/⚠ 等字符
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── 拟合参数（来自公开 ranking 反推，非官方公式）────────────────────────────
FITS = {
    "eigh":  {"a": -32.55, "b": 171.70, "n": 13},
    "lstsq": {"a": -18.04, "b":  81.66, "n": 15},
}

# ── 当前线上状态（README「当前状态」段，2026-10-20 实测 latest）──────────────
# 单位说明：平台 time 字段按 **ms** 计（用 V240 avgT 46.06 s 交叉验证：
#   555,533 / 12 = 46,294 ms = 46.3 s ✓ 与文档 §三 的 46.06 s 吻合）
STATE = {
    "eigh": {
        "sid": "6ad71f9c",
        "variant": "safe128 基态",
        "batch_ms": 404_180,
        "pass": 6, "total": 12,
        "pr_avg": 0.6566,
        "pr": [1.0, 0.9336, 0.0, 1.0, 0.9801, 0.0,
               1.0, 0.9453, 0.0, 1.0, 0.9804, 0.0],
        "rank1_ms": 1939.6, "rank1_score": 95.46,
    },
    "lstsq": {
        "sid": "6ad71ec9",
        "variant": "V603/Axpy",
        "batch_ms": 555_533,
        "pass": 1, "total": 12,
        "pr_avg": 0.9919,
        "pr": None,   # 8×total-1 + c2 差 28 元素（无逐位数据）
        "rank1_ms": 121.5, "rank1_score": 71.07,
    },
}

# ── 整批时间墙（W25 VP-615 双侧夹逼）──────────────────────────────────────
WALL_LO_S, WALL_HI_S = 181.0, 331.0


def score_at(op, t_ms):
    """给定 avgT(ms) 返回拟合分数（负分截断为 0）。"""
    f = FITS[op]
    return max(0.0, f["a"] * math.log10(t_ms) + f["b"])


def raw_score_at(op, t_ms):
    """不截断的原始拟合值（用于看「离入场还差多远」）。"""
    f = FITS[op]
    return f["a"] * math.log10(t_ms) + f["b"]


def time_for(op, target):
    """给定目标分，返回需要的 avgT(ms)。"""
    f = FITS[op]
    return 10.0 ** ((target - f["b"]) / f["a"])


def zero_cross(op):
    """score = 0 的 avgT(ms)：超过它，即使 12/12 Pass 也是 0 分。"""
    return time_for(op, 0.0)


def avg_t_ms(op):
    return STATE[op]["batch_ms"] / STATE[op]["total"]


def fmt_t(ms):
    if ms < 1000:
        return f"{ms:.1f} ms"
    if ms < 60_000:
        return f"{ms/1000:.2f} s"
    return f"{ms/1000:.1f} s"


# ── 输出 ────────────────────────────────────────────────────────────────────
def cmd_table():
    print("=" * 78)
    print("score-vs-avgT 曲线（拟合，非官方公式；t = 12 case 平均耗时）")
    print("=" * 78)
    marks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000,
             10_000, 20_000, 50_000, 100_000, 200_000]
    print(f"{'avgT':>10} | {'整批':>10} | {'eigh':>7} | {'lstsq':>7}")
    print("-" * 78)
    for ms in marks:
        batch = ms * 12 / 1000.0
        e = score_at("eigh", ms)
        l = score_at("lstsq", ms)
        print(f"{fmt_t(ms):>10} | {batch:>8.1f} s | {e:>7.2f} | {l:>7.2f}")
    print("-" * 78)
    for op in ("eigh", "lstsq"):
        z = zero_cross(op)
        print(f"{op:>5} 零分线: avgT > {fmt_t(z)}（整批 {z*12/1000:.1f} s）即 0 分")
    print()


def cmd_decide(as_json=False):
    out = {"wall_s": [WALL_LO_S, WALL_HI_S], "ops": {}}

    for op in ("eigh", "lstsq"):
        st = STATE[op]
        t = avg_t_ms(op)
        batch_s = st["batch_ms"] / 1000.0
        raw = raw_score_at(op, t)
        sc = max(0.0, raw)
        z = zero_cross(op)
        all_pass = st["pass"] == st["total"]

        # 若 12/12 Pass，当前速度能拿多少分
        score_if_pass = sc
        # 要进「有分」区间需要多少倍提速
        speedup_to_score = t / z if t > z else 1.0
        # 要拿 50 分需要多少倍提速
        t50 = time_for(op, 50.0)
        speedup_to_50 = t / t50

        out["ops"][op] = {
            "sid": st["sid"], "variant": st["variant"],
            "batch_s": round(batch_s, 1), "avg_t_ms": round(t, 1),
            "pass": f"{st['pass']}/{st['total']}",
            "pr_avg": st["pr_avg"],
            "raw_score": round(raw, 2), "score_now": round(sc, 2),
            "score_if_12of12": round(score_if_pass, 2),
            "zero_cross_ms": round(z, 1),
            "speedup_to_enter_scoring": round(speedup_to_score, 2),
            "speedup_to_50": round(speedup_to_50, 2),
            "rank1_ms": st["rank1_ms"], "rank1_score": st["rank1_score"],
            "gap_vs_rank1": round(t / st["rank1_ms"], 1),
            "over_wall": batch_s > WALL_LO_S,
        }

    if as_json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return

    print("=" * 78)
    print("第二步 · 决策分析（用拟合式算，零成本）")
    print("=" * 78)
    print(f"整批时间墙 ∈ ({WALL_LO_S:.0f}, {WALL_HI_S:.0f}] s  ← W25 VP-615 双侧夹逼")
    print()

    for op in ("eigh", "lstsq"):
        d = out["ops"][op]
        print(f"── {op} ──  latest {d['sid']}（{d['variant']}）")
        print(f"   整批 {d['batch_s']} s   avgT {fmt_t(d['avg_t_ms'])}   "
              f"Pass {d['pass']}   pr均分 {d['pr_avg']}")
        print(f"   拟合原始分 {d['raw_score']:+.2f}  →  实际 score {d['score_now']:.2f}"
              f"   （未 12/12 Pass ⇒ 平台记 0）")
        print(f"   零分线 avgT {fmt_t(d['zero_cross_ms'])}"
              f"（整批 {d['zero_cross_ms']*12/1000:.1f} s）")
        if d["speedup_to_enter_scoring"] > 1.0:
            print(f"   ⚠ 即使 12/12 Pass，当前速度仍 0 分："
                  f"需提速 {d['speedup_to_enter_scoring']:.2f}× 才进有分区间")
        else:
            print(f"   ✅ 若 12/12 Pass，当前速度即可得 {d['score_if_12of12']:.2f} 分"
                  f"（无需提速）")
        print(f"   拿 50 分需提速 {d['speedup_to_50']:.1f}×"
              f"（avgT → {fmt_t(time_for(op, 50.0))}）")
        print(f"   vs rank1: 慢 {d['gap_vs_rank1']}×"
              f"（rank1 avgT {d['rank1_ms']} ms / {d['rank1_score']} 分）")
        if d["over_wall"]:
            print(f"   ⚠ 整批 {d['batch_s']} s 已超时间墙下界 {WALL_LO_S:.0f} s")
        print()

    # ── 优先级裁决 ──────────────────────────────────────────────────────────
    e, l = out["ops"]["eigh"], out["ops"]["lstsq"]
    print("=" * 78)
    print("优先级裁决")
    print("=" * 78)
    print(f"1. eigh 修 12/12 Pass  →  立即 {e['score_if_12of12']:.0f} 分"
          f"（当前速度就够，无需提速）")
    print(f"2. lstsq 修 12/12 Pass →  仍 {l['score_if_12of12']:.0f} 分"
          f"（需再提速 {l['speedup_to_enter_scoring']:.2f}× 才进有分区间）")
    print(f"3. lstsq 提速到 50 分  →  需 {l['speedup_to_50']:.1f}×"
          f"（当前 avgT {fmt_t(l['avg_t_ms'])} → {fmt_t(time_for('lstsq', 50.0))}）")
    print(f"4. eigh 提速到 50 分   →  需 {e['speedup_to_50']:.1f}×"
          f"（当前 avgT {fmt_t(e['avg_t_ms'])} → {fmt_t(time_for('eigh', 50.0))}）")
    print()
    print("⇒ 结论：**eigh 的 Pass 修复是唯一「零提速即得分」的动作**，优先级最高。")
    print("   lstsq 的 Pass 修复是必要不充分条件（修完仍 0 分，必须同时提速）。")
    print()


def main():
    ap = argparse.ArgumentParser(description="评分拟合决策工具")
    ap.add_argument("--op", choices=["eigh", "lstsq"])
    ap.add_argument("--t", type=float, help="avgT，单位秒")
    ap.add_argument("--target", type=float, help="目标分")
    ap.add_argument("--table", action="store_true", help="打印 score-vs-time 曲线")
    ap.add_argument("--decide", action="store_true", help="当前状态决策分析")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()

    if a.table:
        cmd_table()
        return
    if a.op and a.t is not None:
        ms = a.t * 1000.0
        print(f"{a.op}  avgT {a.t} s  →  score {score_at(a.op, ms):.2f}"
              f"  (原始 {raw_score_at(a.op, ms):+.2f})")
        return
    if a.op and a.target is not None:
        ms = time_for(a.op, a.target)
        print(f"{a.op}  目标 {a.target} 分  →  需要 avgT {fmt_t(ms)}"
              f"（整批 {ms*12/1000:.1f} s）")
        return
    cmd_decide(as_json=a.json)


if __name__ == "__main__":
    main()
