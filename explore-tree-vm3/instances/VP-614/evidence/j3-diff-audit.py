#!/usr/bin/env python3
"""VP-614 J3: diff 审计 + 变体分块 DMA 计数。

- 底：vN200opt-20261020/linalg_eigh_kernel.cpp（期望 md5 936c99bc）
- 变体：variants/W25-V614-n200tile/op_kernel/linalg_eigh.cpp
- 输出：hunks / added / deleted、改动块所在函数、tridiag DMA 站点数、
        分块后运行时 DMA 计数（n=200/256）、UB 占用，以及「数值核心是否被触及」的判定。
"""
import hashlib, json, re, subprocess, sys

BASE = "/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/01-核心资产/eigh工程/versions/vN200opt-20261020/linalg_eigh_kernel.cpp"
VAR = ("/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/"
       "variants/W25-V614-n200tile/op_kernel/linalg_eigh.cpp")
UB = 188416  # EIGH_UB_USABLE

def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()

def fn_body(src, name):
    m = re.search(r"inline void " + name + r"\([^;{]*\)\s*\{", src)
    if not m:
        return None
    b = src.index("{", m.start())
    depth = 0
    for i in range(b, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[b:i + 1]
    return None

# ---------- 1. diff 统计 ----------
d = subprocess.run(["diff", "-u", BASE, VAR], capture_output=True, text=True).stdout
hunks = re.findall(r"^@@ -(\d+),?\d* \+(\d+),?\d* @@(.*)$", d, re.M)
added = sum(1 for l in d.splitlines() if l.startswith("+") and not l.startswith("+++"))
deleted = sum(1 for l in d.splitlines() if l.startswith("-") and not l.startswith("---"))

# ---------- 2. 改动块归属函数 ----------
vsrc = open(VAR, encoding="utf-8", errors="replace").read()
def owner(lineno):
    """变体文件中 lineno 行所属的最内层函数（朴素：向上找含 'inline void X(' 的行）。"""
    lines = vsrc.splitlines()
    for i in range(min(lineno, len(lines)) - 1, -1, -1):
        m = re.search(r"inline void ([A-Za-z0-9_]+)\(", lines[i])
        if m:
            return m.group(1)
    return "<file-scope>"

blocks = [{"old_start": int(a), "new_start": int(b), "ctx": c.strip(), "owner": owner(int(b))}
          for a, b, c in hunks]

# ---------- 3. 数值核心是否被触及 ----------
# 数值核心标记：tf_* 运算原语定义、dlaed*、旋转、merge（M1DMerge*/M1DDlaed*/rot 段）
CORE_PAT = re.compile(r"M1DDlaed|M1DMerge|M1DRot|tf_add\(|tf_mul\(|tf_div\(|tf_sub\(")
# 只检查被删/被改的数值语句（不把"行移入新循环体"算作改动：block 内 tf_ 计算行两侧都有）
numeric_rewrites = []
for line in d.splitlines():
    if line.startswith("---") or line.startswith("+++"):
        continue
    if line.startswith("-") and CORE_PAT.search(line):
        numeric_rewrites.append(line[1:].strip()[:120])

# ---------- 4. DMA 计数 ----------
def blk_rows(n, a_rows):
    # 与 kernel 一致：iFloats = (n <= 200) ? 6*(n+8) : 8
    iFloats = 6 * (n + 8) if n <= 200 else 8
    small = 2 * (12 * n + 80)
    reserved = iFloats * 4 + n * 4 + 8 * 4 + 16 * 4 + a_rows * n * 4 + small * 4
    avail = UB - reserved
    br = avail // (n * 2 * 4) if avail > 0 else 0
    br = min(br, n)
    return br // 8 * 8

def tri_dma(n, br):
    """M1DTridiagGm：每个 k∈[0,n-3) 的 act=n-k-1 行，按 BR 分块：
       pass① 每块 1 次读；pass② 每块 1 读 + 1 写 ⇒ 3 * ceil(act/BR)。"""
    return sum(3 * ((n - k - 1 + br - 1) // br) for k in range(0, n - 2))

def bkt_dma(n):
    return n + (n - 2)          # 未改（N200OPT 原样）

def a_copy(n, rows):
    return (n + rows - 1) // rows

out = {"base": {"path": BASE, "md5": md5(BASE), "bytes": len(open(BASE, "rb").read())},
       "variant": {"path": VAR, "md5": md5(VAR), "bytes": len(open(VAR, "rb").read())},
       "diff": {"hunks": len(hunks), "added": added, "deleted": deleted, "blocks": blocks},
       "numeric_core_rewrites": numeric_rewrites,
       "dma": {}}
tb = fn_body(vsrc, "M1DTridiagGm")
bb = fn_body(vsrc, "M1DBacktransformGm")
out["dma"]["tridiag_dma_sites"] = tb.count("DataCopyPad(") if tb else 0
out["dma"]["bkt_dma_sites"] = bb.count("DataCopyPad(") if bb else 0
out["dma"]["tridiag_body_bytes"] = len(tb) if tb else 0
for n, a_rows in ((200, 32), (256, 32)):
    br = blk_rows(n, a_rows)
    t = tri_dma(n, br)
    b = bkt_dma(n)
    ac, qw, w, sm = a_copy(n, a_rows), a_copy(n, a_rows), 1, 1
    tot = ac + t + b + qw + w + sm
    out["dma"]["n%d" % n] = {"blkRows": br, "aRows": a_rows,
                             "a_copy_dma": ac, "tridiag_dma": t, "bkt_dma": b,
                             "q_writeback_dma": qw, "w_dma": w, "small_mirror_dma": sm,
                             "total_dma": tot}
# N200OPT 基线（同公式，R=1 即逐行）对照
for n in (200, 256):
    base_t = tri_dma(n, 1)
    base_tot = a_copy(n, 8) + base_t + bkt_dma(n) + a_copy(n, 8) + 1 + 1
    out["dma"]["n%d" % n]["n200opt_total_dma"] = base_tot
    out["dma"]["n%d" % n]["speedup"] = round(base_tot / out["dma"]["n%d" % n]["total_dma"], 2)

print(json.dumps(out, indent=2, ensure_ascii=False))
