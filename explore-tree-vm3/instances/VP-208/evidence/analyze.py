#!/usr/bin/env python3
# VP-208 台账统计：同变体重复提交的 time 波动
# 只读 /home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl，不写台账
import json, sys, statistics, collections

LEDGER = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"

rows = []
bad = 0
with open(LEDGER, "r", encoding="utf-8") as f:
    for i, line in enumerate(f, 1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception as e:
            bad += 1
            print("PARSE_FAIL line=%d err=%s" % (i, e), file=sys.stderr)

print("== ledger summary ==")
print("lines_parsed =", len(rows))
print("parse_fail =", bad)
print("distinct variants =", len({r.get("variant") for r in rows}))
print("distinct submission_id =", len({r.get("submission_id") for r in rows}))
print("distinct source_md5 =", len({r.get("source_md5") for r in rows if r.get("source_md5")}))

# --- 1. 同 variant 多次提交 ---
by_variant = collections.defaultdict(list)
for r in rows:
    by_variant[r.get("variant")].append(r)

print("\n== variants submitted more than once ==")
multi_variant = {v: rs for v, rs in by_variant.items() if len(rs) > 1}
for v, rs in sorted(multi_variant.items()):
    print("variant=%s n=%d subids=%s" % (v, len(rs), [x.get("submission_id") for x in rs]))

# --- 2. 按 source_md5 分组（同代码不同名） ---
by_md5 = collections.defaultdict(list)
for r in rows:
    md5 = r.get("source_md5") or ""
    if md5:
        by_md5[md5].append(r)
print("\n== source_md5 submitted more than once ==")
multi_md5 = {m: rs for m, rs in by_md5.items() if len(rs) > 1}
for m, rs in sorted(multi_md5.items()):
    print("md5=%s n=%d variants=%s" % (m, len(rs), [x.get("variant") for x in rs]))

# --- 3. case-id -> [(variant, submission, time, status)] ---
# 侧信道锚点：batch=4 的小 case，time 在 200us 附近
print("\n== case time census (nonzero time only) ==")
cases = collections.defaultdict(list)
for r in rows:
    v = r.get("variant")
    sid = r.get("submission_id")
    for c in r.get("cases") or []:
        t = c.get("time")
        cid = c.get("id")
        if isinstance(t, (int, float)) and t > 0:
            cases[cid].append({
                "variant": v, "submission_id": sid, "time": float(t),
                "status": c.get("status"), "pr": c.get("pr"),
                "best_time": c.get("best_time"),
            })

print("distinct nonzero case ids =", len(cases))
for cid, lst in sorted(cases.items(), key=lambda kv: -len(kv[1])):
    print("case=%s n=%d" % (cid, len(lst)))
    for e in lst:
        print("   variant=%-32s t=%.2f status=%s pr=%s best=%s" % (
            e["variant"], e["time"], e["status"], e["pr"], e["best_time"]))

# --- 4. 目标锚点：time 落在 150~300us 的 batch=4 样本，按 case 归组算波动 ---
print("\n== anchor band 150us < time < 300us (batch=4 candidate) ==")
anchor = {cid: [e for e in lst if 150.0 < e["time"] < 300.0] for cid, lst in cases.items()}
anchor = {cid: lst for cid, lst in anchor.items() if lst}
for cid, lst in anchor.items():
    ts = [e["time"] for e in lst]
    print("case=%s n=%d times=%s" % (cid, len(lst), [round(t, 2) for t in ts]))
    if len(ts) >= 2:
        print("   mean=%.3f range=%.3f stdev=%.3f" % (
            statistics.mean(ts), max(ts) - min(ts),
            statistics.pstdev(ts) if len(ts) > 1 else 0.0))

json.dump({
    "lines_parsed": len(rows),
    "multi_variant": {v: [x.get("submission_id") for x in rs] for v, rs in multi_variant.items()},
    "multi_md5": {m: [x.get("variant") for x in rs] for m, rs in multi_md5.items()},
    "case_counts": {cid: len(lst) for cid, lst in cases.items()},
}, open("/tmp/vm3-VP-208/ledger_summary.json", "w"), ensure_ascii=False, indent=2)
print("\nwrote /tmp/vm3-VP-208/ledger_summary.json")
