# -*- coding: utf-8 -*-
"""mktable.py -- 从 ab_results.json 生成 §4 用的 Markdown 表（每个数字旁带 kernel md5）。"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "ab_results.json", encoding="utf-8"))
md5 = d["md5"]
V = ["pitch", "perm", "pitchperm", "kcs129", "notrans"]
recs = d["records"]

print("变体 md5：")
for k in ["base"] + V:
    print("  %-10s %s" % (k, md5[k]))

print("\n### 逐工况表\n")
hdr = ("| 工况 (n/uplo/family) | base λ-err | base ‖VᵀV−I‖_F | base recon "
       + "".join(" | %s" % v for v in V) + " |")
print(hdr)
print("|" + "---|" * (3 + len(V)))

bad = {v: [] for v in V}
for r in recs:
    b = r["base"]
    tag = "n=%d/up=%d/%s" % (r["n"], r["uplo"], r["family"])
    cells = []
    for v in V:
        x = r[v]
        same = (x["Wh"] == b["Wh"]) and (x["Vh"] == b["Vh"])
        same = same and abs(x["lam_err"] - b["lam_err"]) == 0.0
        same = same and abs(x["orth"] - b["orth"]) == 0.0
        same = same and abs(x["recon"] - b["recon"]) == 0.0
        if not same:
            bad[v].append(tag)
        cells.append("逐位同" if same else "**异** (`%s`)" % x["Wh"][:8])
    print("| %s | %.2e | %.2e | %.2e | %s |"
          % (tag, b["lam_err"], b["orth"], b["recon"], " | ".join(cells)))

print("\n### 汇总\n")
for v in V:
    n = len(recs)
    print("  %-10s md5=%s  逐位相同 %d/%d  例外: %s"
          % (v, md5[v], n - len(bad[v]), n, ", ".join(bad[v]) if bad[v] else "无"))
