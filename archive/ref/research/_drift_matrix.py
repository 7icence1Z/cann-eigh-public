# -*- coding: utf-8 -*-
"""Board / tbest drift analysis:
  - extract tbest per testcase from each snapshot vintage
  - locate our row, dump our times
  - compute drift over time
"""
import json, os

D = os.path.dirname(os.path.abspath(__file__))

VINT = [
    ("eigh_v2_ranking_20261103_2212.json", "11-03 22:13:48"),
    ("_tmp_board47.json",                  "11-04 02:30"),
    ("_score_board47_raw.json",            "11-04 03:23"),
    ("_score_board_now.json",              "11-04 04:32"),
    ("_live_ranking_1104_0645.json",       "11-04 06:45"),
]

def load(p):
    return json.loads(open(os.path.join(D, p), "rb").read().decode("utf-8-sig", errors="replace"))

def tbest_map(j):
    m = {}
    for t in j.get("testcases", []):
        tid = t.get("id") or t.get("_id")
        m[str(tid)] = t.get("tbest")
    return m

def order_ids(m):
    # stable order by suffix hex (same as ID ordering on board)
    return sorted(m.keys(), key=lambda k: int(k[-2:], 16) if len(k) >= 2 else 0)

def main():
    rows_out = {}
    for p, tag in VINT:
        j = load(p)
        m = tbest_map(j)
        rows_out[tag] = (m, j)
        print("=" * 78)
        print("%s  %s  total=%s rows=%d  updatedAt=%s" % (tag, p, j.get("total"), len(j.get("rows", [])), j.get("updatedAt")))

    # choose id order from live
    live = rows_out["11-04 06:45"][0]
    ids = order_ids(live)
    print("\nID order:", ids)

    # build matrix
    tags = [t for _, t in VINT]
    print("\n%-24s" % "cell(id-suffix)", "".join("%16s" % t for t in tags))
    for tid in ids:
        line = "%-24s" % tid[-4:]
        for tg in tags:
            m = rows_out[tg][0]
            line += "%16s" % (m.get(tid) if m.get(tid) is not None else "-")
        print(line)

    # drift table
    print("\n=== drift (relative, negative = tbest got FASTER) ===")
    print("%-6s %12s %12s %12s %10s %10s %10s" % ("suffix", "22:13", "02:30", "06:45", "d(22:13->02:30)", "d(04:32->06:45)", "d(22:13->06:45)"))
    for tid in ids:
        a = rows_out["11-03 22:13:48"][0].get(tid)
        b = rows_out["11-04 02:30"][0].get(tid)
        c = rows_out["11-04 04:32"][0].get(tid)
        d = rows_out["11-04 06:45"][0].get(tid)
        f = lambda x, y: ("%+.4f%%" % ((y - x) / x * 100)) if (x and y) else "-"
        print("%-6s %12s %12s %12s %10s %10s %10s" % (tid[-4:], a, b, d, f(a, b), f(c, d), f(a, d)))

    # our row: find row whose times match our known t vector
    ours_t = {23889: 51.01, 23890: 185.05, 23891: 192802.72, 23892: 48.57,
              23893: 153.15, 23894: 12499.16, 23895: 52.41, 23896: 198.89,
              23897: 188021.82, 23898: 47.94, 23899: 153.58, 23900: 12926.98}
    print("\n=== scan rows for our team (by time signature) ===")
    for p, tag in VINT:
        j = rows_out[tag][1]
        for r in j.get("rows", []):
            res = r.get("results") or []
            tm = {}
            for x in res:
                tm[int(x.get("testcaseId") or x.get("testcase_id"))] = x.get("time")
            hits = 0
            for k, v in ours_t.items():
                if k in tm and tm[k] is not None and abs(tm[k] - v) < 0.05:
                    hits += 1
            if hits >= 10:
                nm = (r.get("user") or {}).get("nickname") if isinstance(r.get("user"), dict) else None
                tn = (r.get("team") or {}).get("team_name") if isinstance(r.get("team"), dict) else r.get("team")
                print("  %s rank=%s score=%s team=%r sub=%r hits=%d" % (tag, r.get("rank"), r.get("score"), tn, nm or r.get("submitter"), hits))

if __name__ == "__main__":
    main()
