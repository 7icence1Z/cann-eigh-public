#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch import bing, csdn, juejin, bilibili, zhihu, weixin
mode = sys.argv[1]; outfile = sys.argv[2]; queries = sys.argv[3:]
fn = {"bing": bing, "csdn": csdn, "juejin": juejin, "bili": bilibili, "zhihu": zhihu, "weixin": weixin}[mode]
with open(outfile, "w", encoding="utf-8") as f:
    for q in queries:
        try: res = fn(q, 20)
        except Exception as e: res = [("EXC", str(e), "")]
        f.write("\n===== [%s] %s -> %d\n" % (mode, q, len(res)))
        for t,u,d in res: f.write("* %s\n  %s\n  %s\n" % (t,u,d))
        f.flush()
print("done", outfile)
