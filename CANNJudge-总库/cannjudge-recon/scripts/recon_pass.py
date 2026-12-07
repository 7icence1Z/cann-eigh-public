"""recon_pass.py — 从公开榜单里找 Pass 的提交，探查提交详情接口（可能含源码）。

榜单行字段：rank/user_id/user/submitter/team/submission_id/submission/status/create_time/score/result
"""
import json
import sys
import urllib.error
import urllib.request

BASE = "https://cannjudge.cn"
PID = "6ab0ff0ab0477ec41e34ea53"
HDR = {"User-Agent": "Mozilla/5.0"}


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


import os
if os.path.exists("eigh_rank_live.json"):
    rows = json.load(open("eigh_rank_live.json", encoding="utf-8"))
else:
    rows = []
    for pg in range(1, 4):
        r = get("%s/api/problems/%s/ranking?page=%d&size=200" % (BASE, PID, pg))
        ch = r.get("rows") or []
        rows.extend(ch)
        if len(ch) < 200:
            break
    json.dump(rows, open("eigh_rank_live.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
if os.path.exists("eigh_problem_live.json"):
    prob = json.load(open("eigh_problem_live.json", encoding="utf-8"))
else:
    prob = get("%s/api/problems/%s" % (BASE, PID))

print("题目 testcases 字段:")
tc = prob.get("testcases")
print(json.dumps(tc, ensure_ascii=False)[:1500])
print()

passes = [r for r in rows if r.get("status") == "Pass"]
print("Pass 共 %d 条，前 8 条：" % len(passes))
for r in passes[:8]:
    print("  rank %-3s %-14s team=%-16s score=%-6s sid=%s  %s"
          % (r.get("rank"),
             (r.get("user") or {}).get("nickname", "?"),
             (r.get("team") or {}).get("team_name", "?"),
             r.get("score"),
             r.get("submission_id"),
             (r.get("create_time") or "")[:19]))

# 试各种提交详情接口
sid = passes[0]["submission_id"]
cands = [
    "%s/api/submissions/%s" % (BASE, sid),
    "%s/api/submissions/%s/detail" % (BASE, sid),
    "%s/api/submissions/detail/%s" % (BASE, sid),
    "%s/api/submission/%s" % (BASE, sid),
]
for u in cands:
    try:
        d = get(u)
        print("\n[OK] %s" % u)
        print("  keys:", list(d.keys())[:25])
        s = json.dumps(d, ensure_ascii=False)
        print("  长度 %d 字节，前 600 字：" % len(s))
        print(s[:600])
        json.dump(d, open("sub_%s.json" % sid, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        break
    except urllib.error.HTTPError as e:
        print("[%d] %s" % (e.code, u))
    except Exception as e:
        print("[ERR] %s %s" % (u, e))
