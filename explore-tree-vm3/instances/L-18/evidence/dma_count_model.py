#!/usr/bin/env python3
"""L-18: count DataCopyPad launches per batch in lstsq kernel (v2-qr style)
and estimate time under fixed-per-call overhead models.

Static model derived from /tmp/vm3-L-18/lstsq/submit/code/op_kernel/linalg_lstsq.cpp
(line numbers quoted below are 1-based, matching read_file output).
"""
import json
import math
import re
import sys
from pathlib import Path

KERNEL = Path("/tmp/vm3-L-18/lstsq/submit/code/op_kernel/linalg_lstsq.cpp")
OUT = Path("/home/wzh/go/verimode3/instances/L-18/evidence")
OUT.mkdir(parents=True, exist_ok=True)

src = KERNEL.read_text().splitlines()
# --- sanity: the call sites the model assumes really exist ---
sites = [(i + 1, l.strip()) for i, l in enumerate(src) if "DataCopyPad(" in l]
assert len(sites) == 18, len(sites)  # 21 grep hits - 3 comment/decl lines

def ceil_div(a, b):
    return (a + b - 1) // b

def count_exact(m, n, k, batch=1):
    """Per-batch DataCopyPad launch count, exactly mirroring the loops."""
    rows = ceil_div(m, 8)                    # R=8 row blocks (L109/L136)
    # 1) transpose A (L109-132): per block 1 read + 2*n writes (AT and AT0)
    t_a = rows * (1 + 2 * n)
    # 2) transpose B (L136-159): per block 1 read + 2*k writes
    t_b = rows * (1 + 2 * k)
    # 3) Householder QR (L163-249)
    qr_base = 2 * n                          # read colJ (L166) + write colJ (L244)
    qr_3a = 2 * (n * (n - 1) // 2)           # c=j+1..n-1: read (L197)+write (L210)
    qr_3b = 2 * n * k                        # all k cols: read (L220)+write (L233)
    qr = qr_base + qr_3a + qr_3b
    # 4) back substitution (L253-273) + one solution write (L279)
    back = k * (1 + n) + 1
    # 5) residuals, only m>n (L289-327): per c, n reads of AT0 + 1 read BT0 + 1 write
    resid = k * (n + 2) if m > n else 0
    per_batch = t_a + t_b + qr + back + resid
    return {
        "m": m, "n": n, "k": k, "batch": batch,
        "transpose_A": t_a, "transpose_B": t_b,
        "qr_total": qr, "qr_base": qr_base, "qr_3a": qr_3a, "qr_3b": qr_3b,
        "backsolve": back, "residuals": resid,
        "per_batch": per_batch,
        "total": per_batch * batch,
    }

def count_batched(m, n, k, G, batch=1):
    """Same kernel with column batching: one 2D DataCopyPad moves G columns.

    2D DataCopyExtParams can carry blockCount=G, blockLen=colBytes, src/dst stride,
    so G columns of the column-major workspace are one launch.
    """
    rows = ceil_div(m, 8)
    t_a = rows * (1 + 2 * ceil_div(n, G))
    t_b = rows * (1 + 2 * ceil_div(k, G))
    qr_base = 2 * n
    # sum over j of ceil((n-1-j)/G), number of read+write batches
    batches_3a = sum(ceil_div(n - 1 - j, G) for j in range(n) if n - 1 - j > 0)
    qr_3a = 2 * batches_3a
    qr_3b = 2 * n * ceil_div(k, G)
    back = k * (1 + ceil_div(n, G)) + 1
    resid = k * (ceil_div(n, G) + 2) if m > n else 0
    per_batch = t_a + t_b + qr_base + qr_3a + qr_3b + back + resid
    return {
        "G": G, "per_batch": per_batch, "total": per_batch * batch,
        "transpose_A": t_a, "transpose_B": t_b,
        "qr_base": qr_base, "qr_3a": qr_3a, "qr_3b": qr_3b,
        "backsolve": back, "residuals": resid,
        "colBytes": m * 4,
        "ub_needed_bytes": G * m * 4,
    }

# G3a params: local/numpy_ref.py:37 -> ("G3a", 768, 384, 4, 1, 1e2)
M, N, K, BATCH = 768, 384, 4, 1
BEST_US = 316.0

exact = count_exact(M, N, K, BATCH)
exact_k1 = count_exact(M, N, 1, 1)
models = {}
for label, ns in (("1us", 1000.0), ("0.3us", 300.0), ("0.1us", 100.0), ("3.64ns", 3.64)):
    us = exact["total"] * ns / 1000.0
    models[label] = {
        "ns_per_call": ns,
        "us": us,
        "ms": us / 1000.0,
        "s": us / 1e6,
        "x_best_316us": us / BEST_US,
        "x_target_2800us": us / 2800.0,
    }

# UB budget: Ascend AIV UB = 192 KiB; kernel already reserves ~31 KiB of small buffers.
UB_BYTES = 192 * 1024
UB_FREE = UB_BYTES - 32 * 1024
G_MAX = UB_FREE // (M * 4)
batched = [count_batched(M, N, K, G) for G in (8, 16, 32, 48, 64)]
for b in batched:
    b["time_us_1us"] = b["total"] * 1.0   # 1us per launch -> us
    b["speedup_vs_exact"] = exact["total"] / b["total"]
    b["ub_fits"] = b["ub_needed_bytes"] <= UB_FREE

# To hit 316us under 1us/launch, launches must be <= 316
launch_budget_for_best = BEST_US / 1.0

result = {
    "kernel": str(KERNEL),
    "sites": [{"line": ln, "code": code} for ln, code in sites],
    "g3a": {"m": M, "n": N, "k": K, "batch": BATCH, "best_time_us": BEST_US,
            "source": "local/numpy_ref.py:37"},
    "count_exact_k4": exact,
    "count_exact_k1": exact_k1,
    "time_models": models,
    "ub": {"total_bytes": UB_BYTES, "free_bytes_assumed": UB_FREE,
           "col_bytes": M * 4, "G_max": G_MAX},
    "batched": batched,
    "launch_budget_for_316us_at_1us": launch_budget_for_best,
    "conclusion": {
        "exact_per_batch": exact["per_batch"],
        "t_at_1us_s": models["1us"]["s"],
        "x_best_at_1us": models["1us"]["x_best_316us"],
        "t_at_3.64ns_us": models["3.64ns"]["us"],
        "x_best_at_3.64ns": models["3.64ns"]["x_best_316us"],
        "batched_G64": next(b for b in batched if b["G"] == 64),
        "speedup_range_G8_G64": [batched[0]["speedup_vs_exact"], batched[-1]["speedup_vs_exact"]],
    },
}

json.dump(result, open(OUT / "dma_count.json", "w"), indent=2, ensure_ascii=False)

lines = []
lines.append("L-18 DMA launch count model  (source: %s)" % KERNEL)
lines.append("G3a = (m=%d, n=%d, k=%d, batch=%d), platform best_time=%dus" % (M, N, K, BATCH, BEST_US))
lines.append("")
lines.append("[DataCopyPad call sites: %d]" % len(sites))
for ln, code in sites:
    lines.append("  L%-4d %s" % (ln, code))
lines.append("")
lines.append("[exact count, k=%d]" % K)
for key in ("transpose_A", "transpose_B", "qr_base", "qr_3a", "qr_3b", "qr_total",
            "backsolve", "residuals", "per_batch", "total"):
    lines.append("  %-14s %10d" % (key, exact[key]))
lines.append("  formula: A:ceil(m/8)*(1+2n)=%d*%d; B:ceil(m/8)*(1+2k)=%d*%d;"
             " QR:n(n+1)+2nk; back:k(n+1)+1; resid:k(n+2)"
             % (ceil_div(M, 8), 1 + 2 * N, ceil_div(M, 8), 1 + 2 * K))
lines.append("")
lines.append("[time models]")
for label, v in models.items():
    lines.append("  %-7s -> %12.1f us = %8.3f ms = %7.4f s ; x%.1f best ; x%.1f 2.8ms-target"
                 % (label, v["us"], v["ms"], v["s"], v["x_best_316us"], v["x_target_2800us"]))
lines.append("")
lines.append("[batched column copies]  UB free=%d B, colBytes=%d B, G_max=%d"
             % (UB_FREE, M * 4, G_MAX))
for b in batched:
    lines.append("  G=%-3d launches=%-7d 1us-model=%8.1f us  speedup=%5.1fx  UB=%d B fits=%s"
                 % (b["G"], b["total"], b["time_us_1us"], b["speedup_vs_exact"],
                    b["ub_needed_bytes"], b["ub_fits"]))
lines.append("")
lines.append("[budget] to reach 316us at 1us/launch need <= %.0f launches/batch; "
             "G=64 still %d launches (%.1fx over)"
             % (launch_budget_for_best, batched[-1]["total"],
                batched[-1]["total"] / launch_budget_for_best))
txt = "\n".join(lines) + "\n"
(OUT / "dma_count.txt").write_text(txt)
print(txt)
