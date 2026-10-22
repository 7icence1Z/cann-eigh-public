#!/usr/bin/env python3
# VP-208 J1: 同 case（同规模）跨提交 time 波动统计
# 输出结构化 JSON 供 J2/J3 使用
import json, collections, statistics, sys

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
OUT = "/tmp/vm3-VP-208/j1_stats.json"

rows = [json.loads(l) for l in open(LEDGER, encoding="utf-8") if l.strip()]

def norm(c):
    """统一 case 字段：兼容 st/status、缺失 time"""
    d = {
        "id": c.get("id"),
        "status": c.get("status", c.get("st")),
        "pr": c.get("pr"),
        "time": c.get("time"),
        "best_time": c.get("best_time"),
        "score": c.get("score"),
    }
    if not isinstance(d["time"], (int, float)):
        d["time"] = None
    return d

# 收集：case_id -> 样本列表
samples = collections.defaultdict(list)
pos_samples = collections.defaultdict(list)   # 位置索引 -> 样本
for r in rows:
    cs = [norm(c) for c in (r.get("cases") or [])]
    for i, c in enumerate(cs):
        if c["time"] is None or c["time"] <= 0:
            continue
        rec = {
            "variant": r.get("variant"), "sid": r.get("submission_id"),
            "ts": r.get("ts"), "time": c["time"], "pr": c["pr"],
            "status": c["status"], "pos": i,
        }
        if c["id"]:
            samples[c["id"]].append(rec)
        pos_samples[i].append(rec)

print("== distinct case ids with time>0 ==", len(samples))
print("== per-position sample counts ==", {i: len(v) for i, v in sorted(pos_samples.items())})

def stats(ts):
    return {
        "n": len(ts), "min": min(ts), "max": max(ts),
        "mean": statistics.mean(ts),
        "range": max(ts) - min(ts),
        "pstdev": statistics.pstdev(ts) if len(ts) > 1 else 0.0,
        "cv_pct": (statistics.pstdev(ts) / statistics.mean(ts) * 100.0) if len(ts) > 1 else 0.0,
    }

report = {"per_case": {}, "per_position": {}}
print("\n== per case id stats ==")
for cid, lst in sorted(samples.items(), key=lambda kv: -statistics.mean([e["time"] for e in kv[1]])):
    ts = [e["time"] for e in lst]
    s = stats(ts)
    s["pair_positions"] = sorted({e["pos"] for e in lst})
    s["best_time_seen"] = []
    report["per_case"][cid] = s
    print("case=%s n=%2d pos=%s mean=%.2f min=%.2f max=%.2f range=%.2f cv=%.2f%%" % (
        cid[:8], s["n"], s["pair_positions"], s["mean"], s["min"], s["max"], s["range"], s["cv_pct"]))

print("\n== per position stats (0..11) ==")
for i, lst in sorted(pos_samples.items()):
    ts = [e["time"] for e in lst]
    s = stats(ts)
    report["per_position"][i] = s
    print("pos=%2d n=%2d mean=%9.2f min=%9.2f max=%9.2f range=%9.2f cv=%5.2f%%" % (
        i, s["n"], s["mean"], s["min"], s["max"], s["range"], s["cv_pct"]))

# 目标锚点：c0（batch=4 主锚点，均值 ~210us）
anchor_id = None
for cid in samples:
    if cid.startswith("6aba2ce4694b590c3ccb5bb4"):
        anchor_id = cid
print("\n== anchor (c0) id =", anchor_id)
if anchor_id:
    lst = sorted(samples[anchor_id], key=lambda e: e["time"])
    print("sorted times:")
    for e in lst:
        print("   %9.2f  %-28s %s" % (e["time"], e["variant"], e["status"]))
    ts = [e["time"] for e in lst]
    print("stats:", json.dumps(stats(ts)))

# 逐对（同规模两实例）差值：pos i vs pos i+6 在同一次提交内
print("\n== intra-submission paired diff (pos i vs i+6, same scale) ==")
pair_rows = []
by_sid = collections.defaultdict(dict)
for r in rows:
    cs = [norm(c) for c in (r.get("cases") or [])]
    for i, c in enumerate(cs):
        if c["time"] and c["time"] > 0:
            by_sid[r.get("submission_id")][i] = c["time"]
for sid, m in by_sid.items():
    for i in range(6):
        if i in m and (i + 6) in m:
            a, b = m[i], m[i + 6]
            pair_rows.append({"sid": sid, "pos": i, "a": a, "b": b,
                              "diff": abs(a - b), "rel_pct": abs(a - b) / max(a, b) * 100.0})
if pair_rows:
    diffs = [p["diff"] for p in pair_rows]
    print("pairs=%d diff mean=%.3f max=%.3f min=%.3f" % (len(pairs) if False else len(pair_rows),
          statistics.mean(diffs), max(diffs), min(diffs)))
    for i in range(6):
        sub = [p["diff"] for p in pair_rows if p["pos"] == i]
        if sub:
            print("  scale-pos %d: n=%d diff mean=%.2f max=%.2f" % (i, len(sub), statistics.mean(sub), max(sub)))

report["pair_rows"] = pair_rows
report["anchor_id"] = anchor_id
json.dump(report, open(OUT, "w"), ensure_ascii=False, indent=2)
print("\nwrote", OUT)
