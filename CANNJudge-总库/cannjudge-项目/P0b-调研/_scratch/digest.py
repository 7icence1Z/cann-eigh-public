#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os, re, urllib.parse
def norm(u):
    m = re.match(r'(https?://[^/]+)(/[^?#]*)', u)
    return (m.group(1)+m.group(2)) if m else u
seen = {}
def load(path, label, keep):
    if not os.path.exists(path): return
    txt = open(path, encoding="utf-8").read()
    for blk in txt.split("\n===== ")[1:]:
        head, _, body = blk.partition("\n")
        q = head.split("->")[0].strip()
        entries = re.findall(r"\* (.*?)\n  (.*?)\n  (.*?)\n", body, re.S)
        shown = 0
        for t, u, d in entries:
            u = u.strip(); t = t.strip(); d = d.strip()
            if not u.startswith("http"): continue
            if not any(k.lower() in (t+d).lower() for k in keep): continue
            k = norm(u)
            if k in seen: continue
            seen[k] = 1
            if shown >= 6: break
            shown += 1
            print("  * %s" % t[:110])
            print("    %s" % k)
            print("    %s" % d[:190])
        if shown: print("  -- [%s]" % q[:70])
KW = ["Ascend C","AscendC","算子","CANN","昇腾","910B","孪生","仿真","调试","调优","环境搭建","安装",
      "matmul","Matmul","矩阵","特征","精度","UB","tiling","Tiling","msprof","CATLASS","踩坑","报错","编译"]
for path, label in [(sys.argv[1], "BATCH")]:
    print("########## %s" % os.path.basename(path))
    load(path, label, KW)
