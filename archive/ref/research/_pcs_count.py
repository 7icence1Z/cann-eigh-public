# -*- coding: utf-8 -*-
"""纯计数分账：静态语句分类 + 动态实测归账（n=256, pkg_vT）。
只读 kernel；输出到 stdout。"""
import csv, re, sys, pathlib

SRC = pathlib.Path(r"D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp")
FN  = pathlib.Path(r"D:\cann2026\ref\research\_fnprof_vT_n256.csv")
GM  = pathlib.Path(r"D:\cann2026\ref\research\_gmrun\gm_n256.txt")

src = SRC.read_bytes().decode("utf-8")
lines = src.split("\n")
if lines and lines[-1] == "":
    lines.pop()

# ---------- function map ----------
fre = re.compile(r'^\s*(?:__aicore__\s+)?(?:inline\s+)?(?:void|int32_t|int64_t|bool|float|TwoFloat|Df)\s+'
                 r'(M1D\w+|linalg_eigh\w*)\s*\(')
fmap = []
for i, ln in enumerate(lines, 1):
    m = fre.match(ln)
    if m and not ln.strip().startswith("//"):
        fmap.append((i, m.group(1)))
print("== 函数起点 (%d 个) ==" % len(fmap))
for a, n in fmap:
    print("%6d %s" % (a, n))

def fn_of(site):
    nm = "<prelude>"
    for a, n in fmap:
        if a <= site:
            nm = n
        else:
            break
    return nm

PHASES = [
    ("S1 三对角化",        [(6670, 6861)]),
    ("S2a D&C 叶子",       [(692, 961), (3058, 3127)]),
    ("S2b D&C 合并",       [(138, 180), (568, 658), (962, 2317), (2318, 3056), (3130, 3187)]),
    ("S2c 定标(org)",      [(6548, 6574)]),
    ("S3 回变换",          [(6266, 6379)]),
    ("S4 PostMGS",         [(6414, 6547)]),
    ("S5 输入输出/杂项",   [(6894, 6903), (7537, 7635)]),
]

def phase_of(site):
    for nm, rs in PHASES:
        for a, b in rs:
            if a <= site <= b:
                return nm
    return "P0 共用内层"

# ---------- static classification ----------
VEC = re.compile(r'(?<![\w.])(?:AscendC::)?(Add|Adds|Sub|Mul|Muls|Div|Sqrt(?!Scalar)|Axpy|Duplicate|'
                 r'Gather|Brcb|Max|Min|Maxs|Mins|Abs|ReduceSum|WholeReduceSum|MulAddDst|Reciprocal)'
                 r'\s*\(')
CP  = re.compile(r'DataCopy(?:Pad|Ext)?\w*\s*[(<]')
FLG = re.compile(r'(SetFlag|WaitFlag|PipeBarrier|SyncAll|CrossCoreSetFlag|CrossCoreWaitFlag|IBSet|IBWait)\s*[<(]')
SV  = re.compile(r'\.(SetValue|GetValue)\s*\(')
CTL = re.compile(r'^\s*(?:\}\s*)?(for|while|if|else|switch|do)\b')

def classify(ln):
    s = ln.strip()
    if not s or s.startswith("//"):
        return None
    body = s.split("//")[0]
    if not body.strip():
        return None
    k = []
    if VEC.search(body):  k.append("vec")
    if CP.search(body):   k.append("cp")
    if FLG.search(body):  k.append("flg")
    if SV.search(body):   k.append("sv")
    if CTL.match(body):   k.append("ctl")
    if not k:
        k.append("sc")
    return k

stat = {}
for nm, rs in PHASES:
    c = dict(vec=0, cp=0, flg=0, sv=0, ctl=0, sc=0, nlines=0, stmts=0, blanks=0)
    for a, b in rs:
        for ln in lines[a - 1:b]:
            k = classify(ln)
            if k is None:
                c["blanks"] += 1
                continue
            c["nlines"] += 1
            body = ln.split("//")[0]
            c["stmts"] += max(1, body.count(";"))
            for t in k:
                c[t] += 1
    stat[nm] = c
c = dict(vec=0, cp=0, flg=0, sv=0, ctl=0, sc=0, nlines=0, stmts=0, blanks=0)
for nm, _ in PHASES:
    for k in c:
        c[k] += stat[nm][k]
stat["合计"] = c

print("\n== 表1 静态（按物理行计；stmt=分号数；一行可同时计入多类）==")
print("%-20s %6s %6s %6s %6s %6s %6s %6s %6s" % ("phase", "行", "语句", "vec", "DataCopy", "flag", "GetSet", "控制流", "纯标量"))
for nm in [p[0] for p in PHASES] + ["合计"]:
    c = stat[nm]
    print("%-20s %6d %6d %6d %6d %6d %6d %6d %6d" % (nm, c["nlines"], c["stmts"], c["vec"], c["cp"], c["flg"], c["sv"], c["ctl"], c["sc"]))

# ---------- dynamic from fnprof ----------
dyn = {}
sites = []
for row in csv.reader(FN.read_text(encoding="utf-8").splitlines()):
    if not row or not row[0].isdigit():
        continue
    site = int(row[0]); op = row[1]
    ops, reps, ele = int(row[2]), int(row[3]), int(row[4])
    get, st, cpin, cpout = int(row[5]), int(row[6]), int(row[7]), int(row[8])
    sites.append(dict(site=site, op=op, ops=ops, reps=reps, ele=ele, get=get, set=st, cpin=cpin, cpout=cpout))

for nm, _ in PHASES:
    dyn[nm] = dict(ops=0, reps=0, ele=0, get=0, set=0, cpin=0, cpout=0, nvecsite=0)
dyn["P0 共用内层"] = dict(ops=0, reps=0, ele=0, get=0, set=0, cpin=0, cpout=0, nvecsite=0)
for r in sites:
    ph = phase_of(r["site"])
    d = dyn[ph]
    d["ops"] += r["ops"]; d["reps"] += r["reps"]; d["ele"] += r["ele"]
    d["get"] += r["get"]; d["set"] += r["set"]
    d["cpin"] += r["cpin"]; d["cpout"] += r["cpout"]
    if r["ops"]:
        d["nvecsite"] += 1

tot = sum(d["ops"] for d in dyn.values())
print("\n== 表1 动态（_fnprof 实测 n=256 uplo=0 batch=1，向量语句总数 %d）==" % tot)
print("%-20s %9s %7s %9s %9s %9s %9s %9s %6s" % ("phase", "vec语句", "占比", "repeat", "ELE", "GetValue", "SetValue", "CPinB", "CPoutB"))
for nm in [p[0] for p in PHASES] + ["P0 共用内层"]:
    d = dyn[nm]
    print("%-20s %9d %6.2f%% %9d %9d %9d %9d %9d %9d" % (nm, d["ops"], 100.0 * d["ops"] / tot, d["reps"], d["ele"], d["get"], d["set"], d["cpin"], d["cpout"]))
d = dict()
for k in ("ops", "reps", "ele", "get", "set", "cpin", "cpout"):
    d[k] = sum(dyn[nm][k] for nm in dyn)
print("%-20s %9d %6.2f%% %9d %9d %9d %9d %9d %9d" % ("合计", d["ops"], 100.0, d["reps"], d["ele"], d["get"], d["set"], d["cpin"], d["cpout"]))

# ---------- dynamic per function ----------
byfn = {}
for r in sites:
    k = fn_of(r["site"])
    b = byfn.setdefault(k, dict(ops=0, get=0, set=0, cpin=0, cpout=0, ele=0, ns=0))
    b["ops"] += r["ops"]; b["get"] += r["get"]; b["set"] += r["set"]
    b["cpin"] += r["cpin"]; b["cpout"] += r["cpout"]; b["ele"] += r["ele"]
    if r["ops"]:
        b["ns"] += 1
print("\n== 动态 按函数（向量语句降序）==")
print("%-24s %9s %7s %9s %9s %9s %9s %4s" % ("fn", "vec语句", "占比", "ELE", "GetValue", "SetValue", "CPinB", "站点"))
for k, v in sorted(byfn.items(), key=lambda kv: -kv[1]["ops"]):
    print("%-24s %9d %6.2f%% %9d %9d %9d %9d %4d" % (k, v["ops"], 100.0 * v["ops"] / tot, v["ele"], v["get"], v["set"], v["cpin"], v["ns"]))

# ---------- GM per line ----------
gm = {}
for row in GM.read_text(encoding="utf-8").splitlines():
    p = row.split()
    if len(p) == 6 and p[0] == "LINE":
        gm[int(p[1])] = tuple(int(x) for x in p[2:])
print("\n== GM 标量访问 按 phase（_gmrun n=256；gm_r/gm_w = GM 侧 float 访问；ub_* = tf_get/tf_set 走 UB 分支）==")
print("%-20s %9s %9s %9s %9s" % ("phase", "gm_r", "gm_w", "ub_r", "ub_w"))
gp = {}
for nm, _ in PHASES:
    gp[nm] = [0, 0, 0, 0]
gp["P0 共用内层"] = [0, 0, 0, 0]
for ln, v in gm.items():
    ph = phase_of(ln)
    for i in range(4):
        gp[ph][i] += v[i]
for nm in [p[0] for p in PHASES] + ["P0 共用内层"]:
    v = gp[nm]
    print("%-20s %9d %9d %9d %9d" % (nm, v[0], v[1], v[2], v[3]))
sums = [sum(gp[nm][i] for nm in gp) for i in range(4)]
print("%-20s %9d %9d %9d %9d" % ("合计", *sums))

# ---------- GM top lines ----------
print("\n== GM 单行 >10000 float 访问（raw 计数，不含裸指针解引用）==")
for ln, v in sorted(gm.items(), key=lambda kv: -(kv[1][0] + kv[1][1])):
    if v[0] + v[1] < 10000:
        break
    print("%6d %-22s r=%-8d w=%-8d  %s" % (ln, fn_of(ln), v[0], v[1], lines[ln - 1].strip()[:80]))
