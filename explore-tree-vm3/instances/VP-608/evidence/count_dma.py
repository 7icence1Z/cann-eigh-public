#!/usr/bin/env python3
"""VP-608 J1: static DMA-call counting for N200GM / N200OPT baselines.

Source of truth = frozen snapshots under the Desktop 总库 versions/.
We locate the *definition* (regex requires `) {`, so forward declarations ending
in `);` are skipped), count DataCopyPad sites inside the body, and evaluate the
runtime count from the loop structure written in that body.
"""
import json, re

BASE = "/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/01-核心资产/eigh工程/versions"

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

def tri_dma(n):
    """M1DTridiagGm: for k in [0,n-3): act=n-k-1; 3*act DataCopyPad each k
       (pass 1 read-only for u, pass 2 read+write for the rank-2 update)."""
    return sum(3 * (n - k - 1) for k in range(0, n - 2))

def bkt_dma(n):
    """M1DBacktransformGm: n ZB-row copies + (n-2) VB-row copies; out in UB."""
    return n + (n - 2)

def a_copy(n, rows):
    return (n + rows - 1) // rows

out = []
for tag, path in [
    ("N200GM",  BASE + "/vN200gm-try1-20261020/linalg_eigh_kernel.cpp"),
    ("N200OPT", BASE + "/vN200opt-20261020/linalg_eigh_kernel.cpp"),
]:
    src = open(path, encoding="utf-8", errors="replace").read()
    tb = fn_body(src, "M1DTridiagGm")
    bb = fn_body(src, "M1DBacktransformGm")
    arows = 8   # aRows for n>128 in both snapshots
    row = {
        "variant": tag, "src": path,
        "M1DTridiagGm_found": tb is not None,
        "M1DBacktransformGm_found": bb is not None,
        "M1DTridiagGm_body_bytes": len(tb) if tb else 0,
        "tridiag_dma_sites": tb.count("DataCopyPad(") if tb else 0,
        "bkt_dma_sites": bb.count("DataCopyPad(") if bb else 0,
        "tridiag_scalar_fallback": "tf_get(t, AB + (beg + i) * n + k)" in (tb or ""),
    }
    for n in (200, 256):
        tdm = tri_dma(n) if tb else 0
        bdm = bkt_dma(n) if bb else 0
        row["n%d" % n] = {
            "a_copy_dma": a_copy(n, arows),
            "tridiag_dma": tdm,
            "bkt_dma": bdm,
            "q_writeback_dma": a_copy(n, arows),
            "w_dma": 1,
            "small_mirror_dma": 1 if n > 128 else 0,
            "total_dma": a_copy(n, arows) + tdm + bdm + a_copy(n, arows) + 1
                         + (1 if n > 128 else 0),
        }
    out.append(row)
print(json.dumps(out, indent=2, ensure_ascii=False))

