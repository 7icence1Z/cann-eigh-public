#!/usr/bin/env python3
"""分析 52 队逐 tc 的 pr，判别 tc4/tc10 的 (n,batch) 规模。只读。"""
import json
import sys

PATH = "/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/02-资料/侦察与情报/判分逆向-20261011/rankers_raw-20261012.json"

d = json.load(open(PATH))
print("队伍数:", len(d))
unset = object()
for k, v in d.items():
    if not isinstance(v, dict):
        print(k, str(v)[:200])
        continue
    res = v.get("result") or v.get("results") or []
    prs = []
    if isinstance(res, list):
        for r in res:
            if isinstance(r, dict):
                prs.append(r.get("precision_ratio", r.get("pr")))
            else:
                prs.append(r)
    print(f"{k:34s} score={v.get('score')} models={v.get('models')}")
    print("   pr =", prs)
