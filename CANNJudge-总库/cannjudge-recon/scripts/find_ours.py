"""find_ours.py — 在 92 行榜单里按「8 Pass + 4 例非满分」的签名找我们自己的提交，
打印逐 case 的 precision_ratio 与 time，作为真实基准。

签名：tc2/tc8 precision_ratio < 1 且 tc3/tc9 precision_ratio ~ 0（我们就这两个是 0）。
共 12 个 case，顺序与题面/我们记的 tc1..tc12 一致。
"""
import json

rows = json.load(open("eigh_rank_live.json", encoding="utf-8"))

print("%-4s %-14s %-9s %-7s %s" % ("rank", "user", "status", "score", "precision_ratio[tc1..tc12]"))
cands = []
for r in rows:
    res = r.get("result") or []
    if len(res) != 12:
        continue
    pr = [x.get("precision_ratio") for x in res]
    npass = sum(1 for x in res if x.get("testcase_status") == "Pass")
    nzero = sum(1 for p in pr if p is not None and p < 1e-6)
    # 我们：8 个 Pass，且恰有 2 个 0
    if npass == 8 and nzero == 2:
        cands.append((r, pr, npass))

print("匹配「8 Pass + 2 例归零」的行：%d 条\n" % len(cands))
for r, pr, npass in cands[:12]:
    print("%-4s %-14s %-9s %-7s %s"
          % (r.get("rank"), (r.get("user") or {}).get("nickname", "?"),
             r.get("status"), r.get("score"),
             " ".join("%.4f" % p if p is not None else "  -  " for p in pr)))

print("\n=== 逐 case 时间参考（rank1 满分队的 time，单位 ms）===")
r0 = rows[0]
t = [x.get("time") for x in r0["result"]]
print(" ".join("%.1f" % x for x in t))

print("\n=== 全部 18 个 Pass 行的逐 case precision_ratio 是否全 1 ===")
bad = 0
for r in rows:
    if r.get("status") != "Pass":
        continue
    pr = [x.get("precision_ratio") for x in (r.get("result") or [])]
    if any(p is not None and p < 1.0 for p in pr):
        bad += 1
        print("  rank %s %s 有不满分 case: %s" % (r.get("rank"), (r.get("user") or {}).get("nickname"), pr))
print("Pass 但存在 <1 的行数:", bad)
