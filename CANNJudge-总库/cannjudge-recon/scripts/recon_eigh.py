"""recon_eigh.py — 拉 eigh 的公开榜单，统计各队成绩。

接口（公开，无需鉴权，见 cannjudge-recon/scripts/refresh.py）：
  GET /api/problems/{pid}                       题目详情
  GET /api/problems/{pid}/ranking?page&size     榜单（rows[].status 等）
"""
import json
import sys
import urllib.request
from collections import Counter

BASE = "https://cannjudge.cn"
PID = "6ab0ff0ab0477ec41e34ea53"          # eigh
HDR = {"User-Agent": "Mozilla/5.0"}


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    p = get("%s/api/problems/%s" % (BASE, PID))
    print("题目详情 keys:", list(p.keys())[:20])
    d = p.get("data", p)
    if isinstance(d, dict):
        for k in ("title", "name", "total_score", "testcase_count", "is_public", "difficulty"):
            if k in d:
                print("  %s = %r" % (k, d[k]))
    json.dump(p, open("eigh_problem_live.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    rows = []
    page = 1
    total = None
    while True:
        r = get("%s/api/problems/%s/ranking?page=%d&size=200" % (BASE, PID, page))
        if total is None:
            total = r.get("total")
            print("\n榜单 total =", total, " keys =", list(r.keys()))
        chunk = r.get("rows") or r.get("data") or []
        if not chunk:
            break
        rows.extend(chunk)
        if len(rows) >= (total or 0) or len(chunk) < 200:
            break
        page += 1
    print("取到 %d 行" % len(rows))
    if rows:
        print("单行字段:", list(rows[0].keys()))
        print("样例行:", json.dumps(rows[0], ensure_ascii=False)[:400])

    st = Counter(str(r.get("status")) for r in rows)
    print("\n状态分布:", dict(st))

    # 每条记录的去重（同队多次提交）
    for key in ("username", "user_name", "team", "teamName", "nickname", "userId", "user_id"):
        if rows and key in rows[0]:
            print("按 %s 的条数: %d 个不同值" % (key, len({r.get(key) for r in rows})))
    json.dump(rows, open("eigh_rank_live.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
