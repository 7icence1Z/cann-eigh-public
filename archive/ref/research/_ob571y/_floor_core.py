# -*- coding: utf-8 -*-
"""W571y TBEST-FLOOR core numeric: board extraction + c(n) power fits.
Read-only on board JSON; writes nothing outside stdout.
"""
import json, math, os

RES = r"D:\cann2026\ref\research"

def load_board():
    p = os.path.join(RES, "_score_board_now.json")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f), p

def cells(b):
    """return tbest list (ordered by testcase id), and rows"""
    tcs = b["testcases"]
    tcs = sorted(tcs, key=lambda t: t["id"])
    tbest = [t["tbest"] for t in tcs]
    rows = b["rows"]
    return tbest, rows

def cs(r):
    L = math.log(r) / math.log(1.5)
    return 100.0 / (1.0 + L)

def score_of(rlist):
    return sum(cs(r) for r in rlist) / 12.0

b, path = load_board()
tbest, rows = cells(b)
print("board file:", path)
print("total:", b.get("total"), "rows:", len(rows))
print("tbest:", tbest)
print()

names = {}
for row in rows:
    names[row["rank"]] = (row["user"]["nickname"] if isinstance(row.get("user"), dict) else str(row.get("user")),
                          row["score"], row["status"])

for rk in sorted(names)[:6]:
    print(rk, names[rk])

# our row
our = None
tgt = None
for row in rows:
    tm = row.get("team") or {}
    nm = (row.get("user") or {}).get("nickname", "")
    if "W" in str(tm.get("team_name", "")) or "路" in str(tm):
        pass
for row in rows:
    if abs(row["score"] - 36.97) < 0.02:
        tgt = row
print("\nrow with score~36.97:", tgt["rank"], tgt["score"], tgt["status"] if tgt else None,
      (tgt.get("user") or {}).get("nickname") if tgt else None)

def times(row):
    res = sorted(row["result"], key=lambda x: x["testcase_id"])
    return [r["time"] for r in res]

def ratios(row):
    t = times(row)
    return [t[i] / tbest[i] for i in range(12)], t

for row in rows:
    if row["rank"] in (1, 2, 3):
        r, t = ratios(row)
        print(f"rank{row['rank']} score={row['score']} recomputed={score_of(r):.4f}")
        print("   r:", [round(x, 4) for x in r])

if tgt is not None:
    r, t = ratios(tgt)
    print(f"\nOUR rank{tgt['rank']} score={tgt['score']} recomputed={score_of(r):.4f}")
    print("   t:", t)
    print("   r:", [round(x, 4) for x in r])
    print("   t-tbest:", [round(t[i] - tbest[i], 3) for i in range(12)])
    print("   cellscore:", [round(cs(x), 4) for x in r])
