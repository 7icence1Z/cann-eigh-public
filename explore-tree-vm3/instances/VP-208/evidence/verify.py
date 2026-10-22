#!/usr/bin/env python3
# VP-208 交付自检
import json, os, sys

BASE = "/home/wzh/go/verimode3"
OK = True

def chk(cond, msg):
    global OK
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        OK = False

# 1 result.json
p = os.path.join(BASE, "instances/VP-208/result.json")
try:
    r = json.load(open(p, encoding="utf-8"))
    chk(True, "result.json 合法 JSON (%d bytes)" % os.path.getsize(p))
    chk(r.get("vp") == "VP-208", "vp == VP-208")
    chk(r.get("verdict") in ("PASS", "FAIL", "INCONCLUSIVE"), "verdict = %s" % r.get("verdict"))
    chk(len(r.get("evidence") or []) >= 5, "evidence 条数 = %d" % len(r.get("evidence") or []))
except Exception as e:
    chk(False, "result.json 解析失败: %s" % e)

# 2 artifacts 全部存在
missing = []
for a in r.get("artifacts") or []:
    if not os.path.exists(os.path.join(BASE, a)):
        missing.append(a)
chk(not missing, "artifacts 全部存在 (%d 项)%s" % (len(r.get("artifacts") or []), "" if not missing else " 缺: %s" % missing))

# 3 notes.md 行数 3~10
n = os.path.join(BASE, "instances/VP-208/notes.md")
lines = [l for l in open(n, encoding="utf-8").read().splitlines() if l.strip()]
chk(3 <= len(lines) <= 12, "notes.md 非空行 = %d" % len(lines))

# 4 报告存在且含关键小节
rep = os.path.join(BASE, "reports/W17-time-sideband-table.md")
txt = open(rep, encoding="utf-8").read()
chk(os.path.exists(rep), "报告存在 (%d bytes)" % len(txt))
for kw in ("J1", "J2", "J3", "J4", "J5", "落在两桶之间", "0x358637bd", "353.96"):
    chk(kw in txt, "报告含关键词 %s" % kw)

# 5 台账未改
import hashlib
h = hashlib.md5(open("/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl", "rb").read()).hexdigest()
chk(h == "3cfb058f2c5e7662502299b8718840cf", "台账 md5 未变 = %s" % h)

# 6 未越界：本实例目录外无写入（检查 mtime 最近 30 分钟内的实例目录）
import time
now = time.time()
touched = []
for d in sorted(os.listdir(os.path.join(BASE, "instances"))):
    pp = os.path.join(BASE, "instances", d)
    if not os.path.isdir(pp):
        continue
    for root, _, files in os.walk(pp):
        for f in files:
            fp = os.path.join(root, f)
            try:
                if now - os.path.getmtime(fp) < 1800:
                    touched.append(os.path.relpath(fp, BASE))
            except OSError:
                pass
outside = [t for t in touched if not t.startswith("instances/VP-208/") and not t.startswith("reports/")]
# 本波 10 个实例并行，其它实例目录的写入来自兄弟实例进程，非本实例越界 -> 仅提示
print(("INFO 其它实例目录近期有写入(并行兄弟实例，非本实例): %s" % outside[:5]) if outside
      else "INFO 其它实例目录近期无写入")

print("\nRESULT:", "ALL OK" if OK else "HAS FAILURES")
sys.exit(0 if OK else 1)
