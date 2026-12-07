# -*- coding: utf-8 -*-
"""Dump tbest per testcase from each board snapshot + live fetch, to measure drift."""
import json, os, sys, io

D = os.path.dirname(os.path.abspath(__file__))
SNAPS = [
    ("eigh_v2_ranking_20261103_2212.json", "2026-11-03 22:12"),
    ("eigh_eigh_v2_raw.json",              "2026-11-03 22:15"),
    ("_tmp_board47.json",                  "2026-11-04 02:30"),
    ("_score_board47_raw.json",            "2026-11-04 03:23"),
    ("_score_board47_page2.json",          "2026-11-04 03:23b"),
    ("_score_board_now.json",              "2026-11-04 04:32"),
]

def load(p):
    raw = open(p, "rb").read().decode("utf-8-sig", errors="replace")
    return json.loads(raw)

def dump(name, tag):
    p = os.path.join(D, name)
    if not os.path.exists(p):
        print("MISSING", name); return None
    j = load(p)
    tc = j.get("testcases") or []
    rows = j.get("rows") or []
    out = {}
    for t in tc:
        out[str(t.get("_id"))] = (t.get("ID"), t.get("tbest"))
    print("== %-34s tag=%s rows=%d total=%s tc=%d" % (name, tag, len(rows), j.get("total"), len(tc)))
    for k, v in out.items():
        print("     tc ID=%-4s _id=%s tbest=%r" % (v[0], k, v[1]))
    return out

if __name__ == "__main__":
    dumps = {}
    for n, tg in SNAPS:
        d = dump(n, tg)
        if d: dumps[n] = d
    # compare
    keys = None
    print("\n\n===== DRIFT COMPARISON =====")
    names = list(dumps.keys())
    for n in names:
        d = dumps[n]
        ids = sorted(d.keys(), key=lambda k: str(d[k][0]))
        print(n, [(d[k][0], d[k][1]) for k in ids])
