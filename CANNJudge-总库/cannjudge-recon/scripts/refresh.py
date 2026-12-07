#!/usr/bin/env python3
"""CANNJudge 数据刷新脚本：拉取 10 题榜单 + 题目详情 + 活动信息到 data/
用法: python3 refresh.py [输出目录，默认 ./data]
"""
import json, os, sys, urllib.request

BASE = "https://cannjudge.cn"
PROBLEMS = {
    "swiglu": "6ab0f890b0477ec41e3146a7",
    "treeline": "6ab0f969b0477ec41e31c112",
    "firecand": "6ab0fb08b0477ec41e32a670",
    "safetybelt": "6ab0fd36b0477ec41e33e401",
    "splineconv": "6ab0fdcab0477ec41e342fc6",
    "det": "6ab0fe98b0477ec41e34a06e",
    "eigh": "6ab0ff0ab0477ec41e34ea53",
    "lstsq": "6ab0ff69b0477ec41e3515bc",
    "pinv": "6ab10035b0477ec41e358e1a",
    "solve": "6ab10091b0477ec41e35b5cc",
}
HDR = {"User-Agent": "Mozilla/5.0"}

def get(url, timeout=30):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
    os.makedirs(out, exist_ok=True)

    # 活动信息
    try:
        act = get("https://gitcode.com/aihub/api/v1/activity/2097551679805423618")
        json.dump(act, open(os.path.join(out, "activity_full.json"), "w"), ensure_ascii=False, indent=1)
        print("activity OK")
    except Exception as e:
        print("activity FAIL:", e)

    # 赛事信息
    try:
        contest = get(f"{BASE}/api/contests/6aa3bb4f2d3dd2c5aeab7eef")
        json.dump(contest, open(os.path.join(out, "cann_contest.json"), "w"), ensure_ascii=False, indent=1)
        print("contest OK")
    except Exception as e:
        print("contest FAIL:", e)

    # 逐题：详情 + 全量榜单
    for name, pid in PROBLEMS.items():
        try:
            p = get(f"{BASE}/api/problems/{pid}")
            json.dump(p, open(os.path.join(out, f"prob_{pid}.json"), "w"), ensure_ascii=False, indent=1)
            r = get(f"{BASE}/api/problems/{pid}/ranking?page=1&size=200")
            json.dump(r, open(os.path.join(out, f"rank_{pid}.json"), "w"), ensure_ascii=False, indent=1)
            npass = sum(1 for row in r.get("rows", []) if row.get("status") == "Pass")
            print(f"{name:<12} total={r.get('total'):>3} pass={npass:>3} OK")
        except Exception as e:
            print(f"{name:<12} FAIL: {e}")

if __name__ == "__main__":
    main()
