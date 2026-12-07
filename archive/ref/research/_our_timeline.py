# -*- coding: utf-8 -*-
"""Build OUR submission timeline across all vintages: submission_id, create_time, 12 times, score."""
import json, os, math

D = os.path.dirname(os.path.abspath(__file__))
VINT = [
    ("eigh_v2_ranking_20261103_2212.json", "11-03 22:13"),
    ("_tmp_board47.json",                  "11-04 02:30"),
    ("_score_board47_raw.json",            "11-04 03:23"),
    ("_score_board_now.json",              "11-04 04:32"),
    ("_live_ranking_1104_0645.json",       "11-04 06:45"),
]
SUF = ["20", "27", "32", "36", "3a", "3e", "42", "46", "4a", "4e", "52", "56"]
NAME = ["c1", "c2", "c3", "c4", "c5", "c6", "c7", "c8", "c9", "c10", "c11", "c12"]

def load(p):
    return json.loads(open(os.path.join(D, p), "rb").read().decode("utf-8-sig", errors="replace"))

def sc(t, tb):
    if not t or not tb: return 0.0
    r = max(1.0, t / tb)
    return 100.0 / (1.0 + math.log(r) / math.log(1.5))

def main():
    seen = {}
    for p, tag in VINT:
        j = load(p)
        tb = {}
        for t in j.get("testcases", []):
            tid = str(t.get("id") or t.get("_id"))
            for i, s in enumerate(SUF):
                if tid.endswith(s): tb[i] = t.get("tbest")
        for r in j.get("rows", []):
            nm = str((r.get("team") or {}).get("team_name", "")) if isinstance(r.get("team"), dict) else str(r.get("team"))
            sub = r.get("submission") or {}
            sid = r.get("submission_id") or sub.get("_id") or ""
            ct = r.get("create_time") or sub.get("create_time") or ""
            if "U-Illll" in nm or "Illll" in nm:
                res = r.get("result") or r.get("results") or []
                arr = [None]*12
                for x in res:
                    tid = str(x.get("testcase_id") or x.get("testcaseId"))
                    for i, s in enumerate(SUF):
                        if tid.endswith(s): arr[i] = x.get("time")
                S = sum(sc(arr[i], tb.get(i)) for i in range(12)) / 12.0
                key = (sid, ct)
                seen.setdefault(key, {"arr": arr, "score": r.get("score"), "calc": S, "tags": [], "rank": r.get("rank"), "status": r.get("status")})
                seen[key]["tags"].append(tag)
    print("=== OUR submission timeline ===")
    for (sid, ct), v in sorted(seen.items(), key=lambda kv: str(kv[0][1])):
        print("\nsid=%s  create_time=%s  seen_at=%s  board_score=%s calc=%.4f status=%s" % (
            sid, ct, ",".join(v["tags"]), v["score"], v["calc"], v["status"]))
        print("   " + " ".join("%s=%s" % (NAME[i], v["arr"][i]) for i in range(12)))
    # pairwise delta between consecutive distinct submissions
    keys = sorted(seen.keys(), key=lambda k: str(k[1]))
    print("\n=== pairwise delta (newer minus older), %% ===")
    for a, b in zip(keys, keys[1:]):
        ta, tb_ = seen[a]["arr"], seen[b]["arr"]
        d = []
        for i in range(12):
            if ta[i] and tb_[i]:
                d.append("%s %+6.2f%%" % (NAME[i], (tb_[i]-ta[i])/ta[i]*100))
        print(" %s -> %s : %s" % (seen[a]["tags"][0], seen[b]["tags"][0], " | ".join(d)))

if __name__ == "__main__":
    main()
