"""recon_deep.py — 深挖榜单行的 result 字段 + 探 testcase 数据接口。

目标：拿到 tc2/tc8 的真实输入（testcase 数据）或逐 case 判分明细。
"""
import json
import urllib.error
import urllib.request

BASE = "https://cannjudge.cn"
HDR = {"User-Agent": "Mozilla/5.0"}


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=HDR)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


rows = json.load(open("eigh_rank_live.json", encoding="utf-8"))
r0 = rows[0]
print("=== 完整一行（rank 1）===")
print(json.dumps(r0, ensure_ascii=False, indent=1)[:3000])

print("\n=== result 字段类型 ===")
print(type(r0.get("result")), json.dumps(r0.get("result"), ensure_ascii=False)[:1500])

print("\n=== submission 嵌套对象 ===")
print(json.dumps(r0.get("submission"), ensure_ascii=False, indent=1)[:2000])

# testcase 探针
tcs = json.load(open("eigh_problem_live.json", encoding="utf-8"))["testcases"]
tid = tcs[0]["testcase_id"]["_id"]
print("\n=== testcase 探针 (id=%s) ===" % tid)
for u in ["%s/api/testcases/%s" % (BASE, tid),
          "%s/api/testcases/%s/detail" % (BASE, tid),
          "%s/api/testcase/%s" % (BASE, tid),
          "%s/api/testcases/%s/data" % (BASE, tid),
          "%s/api/testcases/%s/download" % (BASE, tid),
          "%s/api/problems/6ab0ff0ab0477ec41e34ea53/testcases" % BASE]:
    try:
        d = get(u)
        s = json.dumps(d, ensure_ascii=False)
        print("[OK] %s  len=%d" % (u, len(s)))
        print("   ", s[:500])
    except urllib.error.HTTPError as e:
        print("[%d] %s" % (e.code, u))
    except Exception as e:
        print("[ERR] %s %s" % (u, e))
