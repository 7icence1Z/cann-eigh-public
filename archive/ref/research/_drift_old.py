# -*- coding: utf-8 -*-
"""Inspect the older 11-03 22:12 snapshot structure + live fetch tbest now."""
import json, os, sys, urllib.request

D = os.path.dirname(os.path.abspath(__file__))

def show(name, depth=2):
    p = os.path.join(D, name)
    raw = open(p, "rb").read().decode("utf-8-sig", errors="replace")
    j = json.loads(raw)
    print("=" * 70)
    print(name, "top keys:", list(j.keys())[:40] if isinstance(j, dict) else type(j))
    if isinstance(j, dict):
        for k, v in j.items():
            if isinstance(v, list):
                print("  %-16s list len=%d" % (k, len(v)))
                if v and isinstance(v[0], dict):
                    print("     elem0 keys:", list(v[0].keys()))
            elif isinstance(v, dict):
                print("  %-16s dict keys=%s" % (k, list(v.keys())[:20]))
            else:
                print("  %-16s %r" % (k, v))
    return j

if __name__ == "__main__":
    j = show("eigh_v2_ranking_20261103_2212.json")
    # try to find testcase table
    for k, v in j.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            print("\n--- first 3 of", k)
            for e in v[:3]:
                print("   ", json.dumps(e, ensure_ascii=False)[:600])
