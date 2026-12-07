# -*- coding: utf-8 -*-
"""Locate our row in each vintage, dump our times, recompute board score."""
import json, os, math

D = os.path.dirname(os.path.abspath(__file__))
VINT = [
    ("eigh_v2_ranking_20261103_2212.json", "11-03 22:13:48"),
    ("_tmp_board47.json",                  "11-04 02:30"),
    ("_score_board47_raw.json",            "11-04 03:23"),
    ("_score_board_now.json",              "11-04 04:32"),
    ("_live_ranking_1104_0645.json",       "11-04 06:45"),
]
OURS = {23889: 51.01, 23890: 185.05, 23891: 192802.72, 23892: 48.57,
        23893: 153.15, 23894: 12499.16, 23895: 52.41, 23896: 198.89,
        23897: 188021.82, 23898: 47.94, 23899: 153.58, 23900: 12926.98}
NAME = {23889: "c1", 23890: "c2", 23891: "c3", 23892: "c4", 23893: "c5", 23894: "c6",
        23895: "c7", 23896: "c8", 23897: "c9", 23898: "c10", 23899: "c11", 23900: "c12"}
CELL = {23889: (16, 1), 23890: (64, 4), 23891: (256, 4), 23892: (15, 1), 23893: (50, 3), 23894: (200, 3),
        23895: (16, 1), 23896: (64, 4), 23897: (256, 4), 23898: (15, 1), 23899: (50, 3), 23900: (200, 3)}

def load(p):
    return json.loads(open(os.path.join(D, p), "rb").read().decode("utf-8-sig", errors="replace"))

def res_map(r):
    out = {}
    for x in (r.get("result") or r.get("results") or []):
        tid = x.get("testcase_id") or x.get("testcaseId") or x.get("testcase")
        try:
            n = int(str(tid)[-2:], 16)
        except Exception:
            continue
        # map suffix hex -> virtual id (last 2 hex of 23889..23900 are a20..a56)
        out[n] = (x.get("time"), x.get("testcase_status") or x.get("status"))
    # map by suffix: our ids 23889..23900 correspond to a20,a27,a32,a36,a3a,a3e,a42,a46,a4a,a4e,a52,a56
    order = ["20", "27", "32", "36", "3a", "3e", "42", "46", "4a", "4e", "52", "56"]
    fixed = {}
    for i, suf in enumerate(order):
        v = int(suf, 16)
        if v in out:
            fixed[23889 + i] = out[v]
    return fixed

def score_cell(t, tb):
    if not t or not tb:
        return 0.0
    r = max(1.0, t / tb)
    return 100.0 / (1.0 + math.log(r) / math.log(1.5))

def main():
    for p, tag in VINT:
        j = load(p)
        tb = {}
        for t in j.get("testcases", []):
            tid = str(t.get("id") or t.get("_id"))
            for i, suf in enumerate(["20","27","32","36","3a","3e","42","46","4a","4e","52","56"]):
                if tid.endswith(suf):
                    tb[23889+i] = t.get("tbest")
        print("=" * 90)
        print(tag, p, "rows=%d total=%s" % (len(j.get("rows", [])), j.get("total")))
        found = False
        for r in j.get("rows", []):
            rm = res_map(r)
            hits = 0
            for k, v in OURS.items():
                if k in rm and rm[k][0] is not None and abs(rm[k][0] - v) < 0.05:
                    hits += 1
            if hits >= 8:
                found = True
                nm = (r.get("team") or {}).get("team_name")
                S = 0.0
                print("  OURS: rank=%s score=%s team=%r hits=%d" % (r.get("rank"), r.get("score"), nm, hits))
                print("  %-5s %-10s %12s %12s %10s" % ("cell", "(n,b)", "t", "tbest", "score"))
                for k in sorted(OURS):
                    t = OURS[k]
                    s = score_cell(t, tb.get(k))
                    S += s
                    print("  %-5s %-10s %12.2f %12.2f %10.2f   r=%.4f" % (
                        NAME[k], str(CELL[k]), t, tb.get(k) or -1, s, (t / tb[k]) if tb.get(k) else 0))
                print("  SUM(1/12 * 100/(1+log1.5 r)) = %.4f   (board score=%s)" % (S / 12.0, r.get("score")))
        if not found:
            print("  [our row not found in this vintage]")
            # print top rows' scores
            for r in j.get("rows", [])[:6]:
                print("   rank=%s score=%s team=%r" % (r.get("rank"), r.get("score"), (r.get("team") or {}).get("team_name") if isinstance(r.get("team"), dict) else r.get("team")))

if __name__ == "__main__":
    main()
