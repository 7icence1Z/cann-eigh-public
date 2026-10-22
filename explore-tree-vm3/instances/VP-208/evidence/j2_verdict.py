#!/usr/bin/env python3
# VP-208 J2: 分辨率判定
# 只在"基线正常族"(c0 in [200,225]us) 内估计波动，理由：侧信道探针只部署在
# 正常基线变体上（V70=209.28us / V79 同底），727us 单核慢变体不在候选集合内。
import json, statistics, collections

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
rows = [json.loads(l) for l in open(LEDGER, encoding="utf-8") if l.strip()]

LO, HI = 200.0, 225.0     # 基线正常族窗口
NS_PER_STEP = 3.64       # 乐观下界：eigh 真机标量依赖链速率
STEPS = [0, 10000, 20000, 40000]

def t_at(r, pos):
    cs = r.get("cases") or []
    if pos >= len(cs):
        return None
    t = cs[pos].get("time")
    return float(t) if isinstance(t, (int, float)) and t > 0 else None

# --- 窗口内 c0 样本 ---
c0 = []
for r in rows:
    t = t_at(r, 0)
    if t and LO <= t <= HI:
        c0.append({"variant": r.get("variant"), "time": t, "ts": r.get("ts"),
                   "c6": t_at(r, 6)})
print("== 基线正常族 c0 ∈ [%g,%g] us ==" % (LO, HI))
ts = sorted(x["time"] for x in c0)
print("n=%d min=%.2f max=%.2f mean=%.3f std=%.3f median=%.3f range=%.3f cv=%.2f%%" % (
    len(ts), ts[0], ts[-1], statistics.mean(ts), statistics.pstdev(ts),
    statistics.median(ts), ts[-1] - ts[0], statistics.pstdev(ts) / statistics.mean(ts) * 100))

# --- 窗口内配对差（同提交 c0 vs c6）---
pd = []
for x in c0:
    if x["c6"] and LO <= x["c6"] <= HI:
        pd.append((abs(x["time"] - x["c6"]), x["variant"], x["time"], x["c6"]))
pd.sort()
d = [p[0] for p in pd]
def q(v, k):
    i = (len(v) - 1) * k
    lo, hi = int(i), min(int(i) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)
print("\n== 窗口内同提交配对差 c0 vs c6 ==")
print("n=%d mean=%.3f std=%.3f min=%.3f p50=%.3f p90=%.3f p95=%.3f max=%.3f range=%.3f" % (
    len(d), statistics.mean(d), statistics.pstdev(d), d[0], q(d, .5), q(d, .9), q(d, .95), d[-1], d[-1] - d[0]))
print("最大 5 组:", [(round(x[0], 2), x[1]) for x in pd[-5:]])

# --- J2 判定表 ---
print("\n== J2 预期 Δtime（乐观模型 %.2f ns/步）==" % NS_PER_STEP)
base = statistics.mean(ts)
for s in STEPS:
    exp = s * NS_PER_STEP / 1000.0
    print("  iters=%-6d Δ=%.2f us -> 预期 time=%.2f us" % (s, exp, base + exp))
d_adj = 10000 * NS_PER_STEP / 1000.0
d_adj2 = 20000 * NS_PER_STEP / 1000.0

# --- 三种波动口径 ---
cands = {
    "R1窗口内跨提交极差": ts[-1] - ts[0],
    "R2窗口内配对差极差": d[-1] - d[0],
    "R3窗口内配对差p95": q(d, .95),
    "R4窗口内跨提交std": statistics.pstdev(ts),
    "R5窗口内配对差std": statistics.pstdev(d),
}
print("\n== 波动口径 vs 3x 门槛（Δ_adj=%.2f us, Δ_20k=%.2f us）==" % (d_adj, d_adj2))
verdict = {}
for k, v in cands.items():
    thr = 3 * v
    ok1 = d_adj > thr
    ok2 = d_adj2 > thr
    verdict[k] = {"value": v, "three_x": thr, "delta_adj": d_adj, "pass_adj": ok1,
                  "delta_20k": d_adj2, "pass_20k": ok2, "ratio": d_adj / v if v else None}
    print("  %-22s 波动=%7.3f 3x=%7.3f | Δ36.4 %s (SNR=%.2fx) | Δ72.8 %s" % (
        k, v, thr, "PASS" if ok1 else "FAIL", d_adj / v if v else 0,
        "PASS" if ok2 else "FAIL"))

# --- 全档可分辨性：4 档两两最小间距 = 36.4us ---
print("\n== 4 档投影（用窗口均值 %.2f 为基线）==" % base)
for s in STEPS:
    print("  档 iters=%-6d -> %.2f us" % (s, base + s * NS_PER_STEP / 1000.0))

json.dump({"window": [LO, HI], "n": len(ts), "c0_mean": base,
           "c0_range": ts[-1] - ts[0], "pair_n": len(d), "pair_mean": statistics.mean(d),
           "pair_max": d[-1], "pair_p95": q(d, .95), "candidates": cands,
           "verdict": verdict, "ns_per_step": NS_PER_STEP, "delta_adj": d_adj},
          open("/tmp/vm3-VP-208/j2_verdict.json", "w"), ensure_ascii=False, indent=2)
print("\nwrote /tmp/vm3-VP-208/j2_verdict.json")
