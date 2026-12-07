#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从 hiascend llms.txt 索引取文章，抓取其 llms-content markdown 正文"""
import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch import get
SCR = os.path.dirname(os.path.abspath(__file__))
lines = [l for l in open(os.path.join(SCR, "hiascend_llms.txt"), encoding="utf-8").read().splitlines() if l.startswith("- [")]
ENT = []
for l in lines:
    tm = re.match(r"- \[(.*?)\]\(", l)
    um = re.search(r"\]\((https://[^)]+)\)", l)
    dm = re.search(r"\[详情\]\(([^)]+)\)", l)
    if tm and um:
        ENT.append({"t": tm.group(1), "u": um.group(1), "md": dm.group(1) if dm else None, "raw": l})

def find(kw, limit=40):
    return [e for e in ENT if kw.lower() in e["t"].lower()][:limit]

def fetch_md(e, outdir):
    if not e["md"]: return None
    url = "https://www.hiascend.com/" + e["md"].lstrip("/")
    h = get(url, timeout=60)
    name = re.sub(r"[^0-9A-Za-z一-鿿]+", "_", e["t"])[:70]
    p = os.path.join(outdir, name + ".md")
    open(p, "w", encoding="utf-8").write("URL: %s\n\n%s" % (e["u"], h))
    return p, len(h)

if __name__ == "__main__":
    kws = sys.argv[1:]
    outdir = os.path.join(SCR, "docs"); os.makedirs(outdir, exist_ok=True)
    for kw in kws:
        for e in find(kw, 6):
            r = fetch_md(e, outdir)
            print("%-70s %s" % (e["t"][:68], ("%d bytes" % r[1]) if r else "NO-MD"))
