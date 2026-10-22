#!/usr/bin/env python3
"""dump rankers 首个队伍的完整结构。只读。"""
import json

PATH = "/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/02-资料/侦察与情报/判分逆向-20261011/rankers_raw-20261012.json"
d = json.load(open(PATH))
k0 = list(d.keys())[0]
print("KEY:", k0)
print(json.dumps(d[k0], ensure_ascii=False, indent=1)[:3000])
