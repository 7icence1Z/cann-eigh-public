#!/usr/bin/env python3
# VP-208 J1 精细：c0 锚点波动分解
# 口径 A: 同提交内 c0(pos0) vs c6(pos6) —— 同一二进制/同一时刻/同规模两实例
# 口径 B: 同一 case id 跨提交（不同变体代码）
import json, collections, statistics

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
rows = [json.loads(l) for l in open(LEDGER, encoding="utf-8") if l.strip()]

# 已知"设计性慢"变体：单核串行 / 禁并发，按其 decision 语义排除
DESIGN_SLOW = {
    "W15-V54-b3singlecore",  # 强制单核跑全部 4 batch
    "v16-serial",            # 串行
    "v18-bbar",              # 串行+屏障
}
SLOW_REASON = "decision 明示单核/串行实现，非噪声"

def time_at(r, pos):
    cs = r.get("cases") or []
    if pos >= len(cs):
        return None
    t = cs[pos].get("time")
    return float(t) if isinstance(t, (int, float)) and t > 0 else None

# --- 口径 A: 同提交内配对 ---
pairs = []
for r in rows:
    a, b = time_at(r, 0), time_at(r, 6)
    if a and b:
        pairs.append({
            "variant": r.get("variant"), "sid": r.get("submission_id"),
            "ts": r.get("ts"), "c0": a, "c6": b,
            "diff": abs(a - b), "mean_pair": (a + b) / 2.0,
            "design_slow": r.get("variant") in DESIGN_SLOW,
        })

clean = [p for p in pairs if not p["design_slow"]]
diffs = sorted(p["diff"] for p in clean)
def pct(v, q):
    if not v: return 0.0
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)

print("== 口径 A: 同提交内 c0 vs c6 配对（n=%d，剔除设计慢 %d）==" % (len(clean), len(pairs) - len(clean)))
print("diff: mean=%.3f std=%.3f min=%.3f p50=%.3f p90=%.3f p95=%.3f max=%.3f range=%.3f" % (
    statistics.mean(diffs), statistics.pstdev(diffs), diffs[0],
    pct(diffs, 0.5), pct(diffs, 0.9), pct(diffs, 0.95), diffs[-1], diffs[-1] - diffs[0]))
print("\ntop-8 最大配对差:")
for p in sorted(clean, key=lambda x: -x["diff"])[:8]:
    print("  diff=%7.2f  c0=%9.2f c6=%9.2f  %-28s %s" % (p["diff"], p["c0"], p["c6"], p["variant"], p["ts"]))
print("\n全 78 配对 diff（升序）:")
print("  " + ", ".join("%.2f" % d for d in diffs))

# --- 口径 B: 同一 case id 跨提交 ---
ANCHOR = "6aba2ce4694b590c3ccb5bb4"
vals = []
for r in rows:
    for c in (r.get("cases") or []):
        if c.get("id") == ANCHOR:
            t = c.get("time")
            if isinstance(t, (int, float)) and t > 0:
                vals.append({"variant": r.get("variant"), "time": float(t),
                             "design_slow": r.get("variant") in DESIGN_SLOW,
                             "ts": r.get("ts")})
norm = sorted([v for v in vals if not v["design_slow"]], key=lambda x: x["time"])
ts = [v["time"] for v in norm]
print("\n== 口径 B: c0 跨提交（n=%d 正常，剔除设计慢 %d）==" % (len(ts), len(vals) - len(ts)))
print("mean=%.3f std=%.3f min=%.3f p50=%.3f max=%.3f range=%.3f cv=%.2f%%" % (
    statistics.mean(ts), statistics.pstdev(ts), ts[0], statistics.median(ts), ts[-1],
    ts[-1] - ts[0], statistics.pstdev(ts) / statistics.mean(ts) * 100))
print("剔除设计慢后仍偏离 >2σ 的:")
mu, sd = statistics.mean(ts), statistics.pstdev(ts)
for v in norm:
    z = (v["time"] - mu) / sd
    if abs(z) > 2:
        print("  t=%9.2f z=%+.2f %-28s %s" % (v["time"], z, v["variant"], v["ts"]))

# --- 代际分组（W15 同代微调族）---
print("\n== W15 同代族（设计上仅 b3 探针差异，最接近同变体）==")
w15 = [v for v in norm if str(v["variant"]).startswith("W15-")]
if w15:
    wt = [v["time"] for v in w15]
    print("n=%d mean=%.2f min=%.2f max=%.2f range=%.2f" % (len(wt), statistics.mean(wt), min(wt), max(wt), max(wt) - min(wt)))
    print("  " + ", ".join("%s=%.2f" % (v["variant"].replace("W15-", ""), v["time"]) for v in w15))

json.dump({"pairs": pairs, "clean_diffs": diffs, "c0_samples": vals,
           "stats_A": {"n": len(diffs), "mean": statistics.mean(diffs), "max": diffs[-1],
                       "p50": pct(diffs, 0.5), "p95": pct(diffs, 0.95)},
           "stats_B": {"n": len(ts), "mean": statistics.mean(ts), "std": statistics.pstdev(ts),
                       "min": ts[0], "max": ts[-1], "range": ts[-1] - ts[0]}},
          open("/tmp/vm3-VP-208/j1_detail.json", "w"), ensure_ascii=False, indent=2)
print("\nwrote /tmp/vm3-VP-208/j1_detail.json")
