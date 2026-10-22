import json

path = "/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl"
recs = []
for i, l in enumerate(open(path)):
    l = l.strip()
    if not l:
        continue
    recs.append((i, json.loads(l)))

keep = [89, 90, 92, 93, 94, 96, 99, 100, 101, 103]
for i, d in recs:
    if i not in keep:
        continue
    prs = [c.get("pr") for c in d.get("cases", [])]
    print(i, d.get("variant"), "| http", d.get("http"), "|", d.get("status"),
          "| pass", (d.get("verdict") or {}).get("pass"), "/", (d.get("verdict") or {}).get("total"))
    for idx, p in enumerate(prs):
        print("    c%-2d %s" % (idx, p))
    print("    case-ids-order:", ",".join(c.get("id", "")[-4:] for c in d.get("cases", [])))
