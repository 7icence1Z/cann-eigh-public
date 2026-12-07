#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze.py —— 合成同步探针的读数 / 推导脚本（只在 PC 上跑，不需要 NPU）

它做的事：
  1) 读一个采样点目录下的 <prefix>__PipeUtilization.csv + <prefix>__OpBasicInfo.csv
  2) 频率自证：aiv_total_cycles / aiv_time 必须落在 [1750, 1850]（真值 1800）
  3) blockDim 固定 1 ⇒ PipeUtilization 每个 launch 恰好 1 行；
     host 是按 K 臂交错发射的 ⇒ 行序 = 发射序，行号 % nArms = 臂号。
     于是「同一时钟状态下的相邻两次 launch」可以直接配对相减。
  4) 三种 τ 估计量（都归一到「每迭代」，即「每对同步」或「每步排空」）：
        tau1 = [W(K=1) - W(K=0)] / N        # 第一对的满队列排水价
        tau2 = [W(Kmax) - W(K=1)] / ((Kmax-1)N)  # 后续对的价（此时队列已空）
        tau3 = [W(Kmax) - W(K=0)] / (Kmax*N)     # 摊到每对（0.196 那个量的对应物）
     同时给 pairing（同组内相减）与 arm 中位数两套口径。

用法：
  python3 analyze.py --dir /tmp/msprof/P5 --n 32 --arms 4
  python3 analyze.py --selftest     # 造三个假设的合成 CSV，验证整条读数链能分开它们
"""

import argparse
import csv
import glob
import math
import os
import random
import statistics
import sys

# ---------------------------------------------------------------- CSV 读取

COL_CYCLE = "aiv_total_cycles"
COL_TIME = "aiv_time(us)"
COL_WAIT = "aiv_scalar_wait_time(us)"
COL_VEC = "aiv_vec_time(us)"
COL_SCALAR = "aiv_scalar_time(us)"
COL_VSTALL = "aiv_scalar_vector_stall_time(us)"
COL_BLOCK = "block_id"

FREQ_NOMINAL = 1800.0     # 拍 / 原始时间单位（见报告 §0）


def find_csv(directory, pattern):
    hits = sorted(glob.glob(os.path.join(directory, pattern)))
    if not hits:
        raise SystemExit("找不到 %s 于 %s" % (pattern, directory))
    return hits


def read_rows(path):
    with open(path, "r", newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit("%s 没有数据行" % path)
    return rows


def pick_pipe_csv(directory, prefix=None):
    if prefix:
        return find_csv(directory, prefix + "__PipeUtilization.csv")[0]
    hits = find_csv(directory, "*__PipeUtilization.csv")
    if len(hits) > 1:
        sys.stderr.write("[warn] 目录里有 %d 个 PipeUtilization.csv，取第一个：%s\n"
                         % (len(hits), os.path.basename(hits[0])))
    return hits[0]


def to_float(row, key):
    v = row.get(key, "")
    if v is None or v == "" or v == "NA":
        return float("nan")
    try:
        return float(v)
    except ValueError:
        return float("nan")


# ---------------------------------------------------------------- 统计工具

def med(xs):
    xs = [x for x in xs if not math.isnan(x)]
    return statistics.median(xs) if xs else float("nan")


def robust_sigma(xs):
    xs = [x for x in xs if not math.isnan(x)]
    if len(xs) < 3:
        return float("nan")
    m = statistics.median(xs)
    mad = statistics.median([abs(x - m) for x in xs])
    return 1.4826 * mad


def se_of_median(xs):
    """中位数的标准误 1.2533*sigma/sqrt(n)，sigma 用 MAD 稳估计"""
    xs = [x for x in xs if not math.isnan(x)]
    if len(xs) < 3:
        return float("nan")
    return 1.2533 * robust_sigma(xs) / math.sqrt(len(xs))


def rel_pct(se, val):
    if val == 0 or math.isnan(val) or math.isnan(se):
        return float("nan")
    return 100.0 * abs(se / val)


# ---------------------------------------------------------------- 核心推导

def analyze_point(directory, n_iter, n_arms, prefix=None, expect_rows=None):
    path = pick_pipe_csv(directory, prefix)
    rows = read_rows(path)

    freqs = []
    for r in rows:
        t = to_float(r, COL_TIME)
        c = to_float(r, COL_CYCLE)
        if t and t > 0:
            freqs.append(c / t)
    freq_med = med(freqs)
    freq_ok = (not math.isnan(freq_med)) and 1750.0 < freq_med < 1850.0

    if expect_rows is not None and len(rows) > expect_rows:
        drop = len(rows) - expect_rows
        rows = rows[drop:]
        note = "按 expect_rows=%d 丢弃头部 %d 行" % (expect_rows, drop)
    else:
        note = "全用"

    cycles = [to_float(r, COL_CYCLE) for r in rows]
    waits = [to_float(r, COL_WAIT) for r in rows]
    vstalls = [to_float(r, COL_VSTALL) for r in rows]

    n_groups = len(cycles) // n_arms
    if n_groups < 3:
        raise SystemExit("有效行数 %d 太少（n_arms=%d），拿不到 >=3 组" % (len(cycles), n_arms))

    groups = [cycles[g * n_arms:(g + 1) * n_arms] for g in range(n_groups)]

    arm_med = [med([groups[g][a] for g in range(n_groups)]) for a in range(n_arms)]
    arm_se = [se_of_median([groups[g][a] for g in range(n_groups)]) for a in range(n_arms)]

    def paired(a, b):
        d = [groups[g][b] - groups[g][a] for g in range(n_groups)]
        return med(d), se_of_median(d)

    kmax = n_arms - 1
    inv_n = 1.0 / float(n_iter)
    d10, s10 = paired(0, 1)
    d0k, s0k = paired(0, kmax)
    if kmax >= 2:
        d1k, s1k = paired(1, kmax)
        tau2 = d1k / (kmax - 1) * inv_n
        se2 = s1k / (kmax - 1) * inv_n
    else:
        tau2 = float("nan")
        se2 = float("nan")

    wait_med = med(waits)
    vstall_med = med(vstalls)

    return {
        "file": path,
        "rows": len(rows),
        "note": note,
        "n_groups": n_groups,
        "freq": freq_med,
        "freq_ok": freq_ok,
        "arm_med": arm_med,
        "arm_se": arm_se,
        "tau1": d10 * inv_n, "se1": s10 * inv_n,
        "tau2": tau2, "se2": se2,
        "tau3": d0k / kmax * inv_n, "se3": s0k / kmax * inv_n,
        "wait_med": wait_med,
        "wait_per_pair": wait_med / (n_iter * kmax) if n_iter and kmax else float("nan"),
        "vstall_med": vstall_med,
    }


def report(res, label=""):
    print("=" * 78)
    print("采样点 %s   file=%s" % (label, os.path.basename(res["file"])))
    print("  行数=%d (%s)  组数=%d  频率自证=%.1f  [%s]"
          % (res["rows"], res["note"], res["n_groups"], res["freq"],
             "OK" if res["freq_ok"] else "**失败：本点作废**"))
    print("  各臂中位数(拍/launch): " + ", ".join("%.0f" % v for v in res["arm_med"]))
    print("  tau1 = %8.1f +- %7.1f  (%5.1f%%)  <- 第一对的满队列排水价(每迭代)"
          % (res["tau1"], res["se1"], rel_pct(res["se1"], res["tau1"])))
    if not math.isnan(res["tau2"]):
        print("  tau2 = %8.1f +- %7.1f  (%5.1f%%)  <- 后续对的价(队列已空)"
              % (res["tau2"], res["se2"], rel_pct(res["se2"], res["tau2"])))
    print("  tau3 = %8.1f +- %7.1f  (%5.1f%%)  <- 摊到每对(=0.196 那个量)"
          % (res["tau3"], res["se3"], rel_pct(res["se3"], res["tau3"])))
    print("  aiv_scalar_wait_time 中位数=%.0f 拍；/(N*Kmax)=%.1f 拍/对"
          % (res["wait_med"], res["wait_per_pair"]))
    print("  aiv_scalar_vector_stall_time 中位数=%.0f 拍（队列满背压指示）"
          % res["vstall_med"])


def classify(tau1, se1, tau2, se2, rep1=None, rep8=None, m16=None, m64=None,
             s0=None, s96=None):
    """四选一判决。每个对照点都传 (值, 标准误)，比值只在统计显著时才使用。

       A = tau1(rep=8)/tau1(rep=1)     排水量是否随「向量工作量」走
       B = tau1(S=96)-tau1(S=0)        同步价是否随「标量工作」走（用绝对差，避免除零）
       C = tau1(M=64)/tau1(M=16)       同步价是否随「在飞条数」走

       H1（槽位常数 16 拍）  : A~1.0  B~0     C~4.0   绝对值 ~16*min(M,64)
       H2（排水=当步向量活） : A~2.8  B~0     C~4.0   绝对值 ~M*t_op(rep)
       H3（标量暴露）        : A~1.0  B>>0    C~1.0   绝对值 ~S*lat
       H0（纯 flag 往返）    : A~1.0  B~0     C~1.0   绝对值 ~10~40
    """
    out = []
    if not math.isnan(tau2) and not math.isnan(tau1) and tau1 > 4.0 * max(se1, 1e-9):
        if tau1 > 3.0 * max(abs(tau2), 1e-9):
            out.append("K 曲线凹：tau1 >> tau2 ⇒ 第一对把队列排空，后续对近乎免费")
        elif abs(tau1 - tau2) <= 0.35 * abs(tau1):
            out.append("K 曲线近线性：tau1 ≈ tau2 ⇒ 每一对都要重新付一次")

    sig_b = False
    if s0 is not None and s96 is not None:
        d = s96[0] - s0[0]
        sd = math.hypot(s96[1], s0[1])
        sig_b = d > 4.0 * max(sd, 1e-9)
        out.append("B: tau1(S=96) - tau1(S=0) = %+.1f +- %.1f 拍  [%s]"
                   % (d, sd, "显著 ≠0 ⇒ H3" if sig_b else "与 0 无差别"))

    ratio_a = float("nan")
    if rep1 is not None and rep8 is not None and rep1[0] > 4.0 * max(rep1[1], 1e-9):
        ratio_a = rep8[0] / rep1[0]
        out.append("A: tau1(rep8)/tau1(rep1) = %.2f   [H2 预测≈2.81；其余≈1.00]" % ratio_a)

    ratio_c = float("nan")
    if m16 is not None and m64 is not None and m16[0] > 4.0 * max(m16[1], 1e-9):
        ratio_c = m64[0] / m16[0]
        out.append("C: tau1(M=64)/tau1(M=16) = %.2f   [H1/H2 预测≈4.0；H0/H3 预测≈1.0]"
                   % ratio_c)

    if sig_b:
        out.append("判决：H3（同步价 = 被暴露的标量时间）成立")
    elif not math.isnan(ratio_a) and ratio_a > 1.6:
        out.append("判决：H2（排水量 = 当步向量工作量）成立")
    elif not math.isnan(ratio_c) and ratio_c > 2.0:
        out.append("判决：H1（排放量 = 槽位数 × 固定 16 拍）成立")
    elif not math.isnan(ratio_a) or not math.isnan(ratio_c):
        out.append("判决：H0（纯 flag 往返 / 固定小常数）成立")
    else:
        out.append("判决：缺可用对照点（tau1 与噪声同量级，需加大 N 或 GROUPS）")
    return out


# ---------------------------------------------------------------- 自检：造合成 CSV

def _write_fake(directory, rows, prefix="Default"):
    os.makedirs(directory, exist_ok=True)
    cols = [COL_BLOCK, "sub_block_id", COL_TIME, COL_CYCLE, COL_VEC, COL_WAIT, COL_SCALAR, COL_VSTALL]
    with open(os.path.join(directory, "%s__PipeUtilization.csv" % prefix),
              "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(directory, "%s__OpBasicInfo.csv" % prefix),
              "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Op Name", "Op Type", "Task Duration(us)", "Block Dim", "Mix Block Dim",
                    "Device Id", "Pid", "Current Freq", "Rated Freq"])
        for r in rows:
            w.writerow(["probe_sync", "vector", r[COL_TIME], 1, "NA", 0, 1, 1800, 1800])


def _synth_point(directory, kind, M, n_iter, n_arms, t_op, s_knob=0, groups=30,
                 floor=20.0, eps=4.0, lam=100.0, scalar_lat=6.0, jitter=0.005, seed=1):
    """造一份「若该假设为真会看到什么」的合成 CSV。

    kind:
      H1 = 每一对都收 16*min(M,64)
      H2 = 只有第一对收 M*t_op(rep)，后续对 ≈ eps
      H3 = 只有第一对收 s_knob*scalar_lat（向量排水不是机制，机制是标量暴露）
      H0 = 只有第一对收 lam（固定 flag 往返）
    """
    rng = random.Random(seed)
    rows = []
    for _ in range(groups):
        for a in range(n_arms):
            K = a
            vec = M * t_op
            sca = s_knob * scalar_lat
            work = n_iter * (max(vec, sca) + floor)          # K=0：标量与向量重叠
            if K > 0:
                if kind == "H1":
                    work += n_iter * (K * 16.0 * min(M, 64))
                else:
                    if kind == "H2":
                        pair = min(M, 64) * t_op
                    elif kind == "H3":
                        pair = sca
                    else:
                        pair = lam
                    work += n_iter * (pair + (K - 1) * eps)   # K>0：不再重叠
            w = work * (1.0 + rng.gauss(0.0, jitter))
            rows.append({COL_BLOCK: 0, "sub_block_id": "vector0",
                         COL_TIME: "%.6f" % (w / FREQ_NOMINAL),
                         COL_CYCLE: "%.0f" % w,
                         COL_VEC: "%.0f" % (n_iter * vec),
                         COL_WAIT: "%.0f" % (n_iter * K * 200.0),
                         COL_SCALAR: "%.0f" % (n_iter * max(sca, floor)),
                         COL_VSTALL: "0"})
    _write_fake(directory, rows)


def truth(kind, M, t_op, s_knob=0, scalar_lat=6.0):
    if kind == "H1":
        return 16.0 * min(M, 64), 16.0 * min(M, 64), 16.0 * min(M, 64)
    if kind == "H2":
        t1 = min(M, 64) * t_op
    elif kind == "H3":
        t1 = s_knob * scalar_lat
    else:
        t1 = 100.0
    return t1, 4.0, (t1 + 2 * 4.0) / 3.0


def selftest():
    tmp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_selftest_tmp")
    tops = {1: 5.93 + 2.07 * 1, 4: 5.93 + 2.07 * 4, 8: 5.93 + 2.07 * 8}
    print("自检：四个假设各造 5 个采样点（rep=1/8、M=16、S=96 三个对照），")
    print("      每组 30 组 x 4 臂，jitter=0.5%，验证读数链能否自动分离它们\n")
    for kind in ("H1", "H2", "H3", "H0"):
        pts = {
            "r4_m64": dict(rep=4, M=64, S=0),
            "r1_m64": dict(rep=1, M=64, S=0),
            "r8_m64": dict(rep=8, M=64, S=0),
            "r4_m16": dict(rep=4, M=16, S=0),
            "r4_m64_s96": dict(rep=4, M=64, S=96),
        }
        res = {}
        for name, p in pts.items():
            d = os.path.join(tmp, "%s_%s" % (kind, name))
            _synth_point(d, kind, p["M"], 32, 4, tops[p["rep"]], s_knob=p["S"])
            res[name] = analyze_point(d, 32, 4)
        r4 = res["r4_m64"]
        report(r4, "%s / rep=4 / M=64 / S=0" % kind)
        t = truth(kind, 64, tops[4])
        print("  真值: tau1=%.0f tau2=%.0f tau3=%.0f" % t)
        print("  [判决线索]")
        P = lambda k: (res[k]["tau1"], res[k]["se1"])
        for s in classify(r4["tau1"], r4["se1"], r4["tau2"], r4["se2"],
                          rep1=P("r1_m64"), rep8=P("r8_m64"),
                          m16=P("r4_m16"), m64=P("r4_m64"),
                          s0=P("r4_m64"), s96=P("r4_m64_s96")):
            print("    - " + s)
        print()


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="采样点目录（含 *__PipeUtilization.csv）")
    ap.add_argument("--prefix", default=None, help="CSV 前缀，例如 Default")
    ap.add_argument("--n", type=int, default=32, help="N（迭代数）")
    ap.add_argument("--arms", type=int, default=4, help="K 臂个数（PROBE_KLIST 长度）")
    ap.add_argument("--expect-rows", type=int, default=None,
                    help="期望的 launch 行数（=GROUPS*arms）；多出来的从头部丢弃")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.dir:
        ap.error("要么 --dir，要么 --selftest")
    res = analyze_point(args.dir, args.n, args.arms, args.prefix, args.expect_rows)
    report(res, args.dir)
    print("  [判决线索]")
    for s in classify(res["tau1"], res["se1"], res["tau2"], res["se2"]):
        print("    - " + s)
    print("\n  tau 单位=拍/对；换算成榜面单位：除以 1800。")


if __name__ == "__main__":
    main()
