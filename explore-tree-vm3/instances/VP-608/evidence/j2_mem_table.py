#!/usr/bin/env python3
"""VP-608 J2: UB/GM byte accounting for the proposed n>128 path (UB-resident block
+ contiguous DataCopyPad row-block staging), computed from the *actual* InitBuffer
expressions in submit/code/op_kernel/linalg_eigh.cpp.

All numbers are bytes unless noted.  EIGH_UB_USABLE = 188416 (kernel constant).
"""
import json

UB = 188416
K = "/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp"

def tierA(n):
    """129<=n<=151: AB (n^2 TwoFloat) fully resident; tBkt/tSmall reuse the AB region
    (they are needed only after tridiag, when AB is dead except DB/EB)."""
    ab   = 8 * n * n
    ti   = 6 * (n + 8) * 4
    tw   = n * 4
    tm1  = 8 * 4
    tq   = 16 * 4
    fixed = ti + tw + tm1 + tq
    return {
        "tier": "A: AB full-resident", "n": n,
        "tAB": ab, "tI": ti, "tw": tw, "tM1": tm1, "tQ_placeholder": tq,
        "tBkt_tSmall": "reuse tAB region (0 extra)",
        "total": ab + fixed, "headroom": UB - (ab + fixed),
        "fits": ab + fixed <= UB,
    }

def tierBC(n, R):
    """152<=n<=256: AB staged as R rows x n cols of TwoFloat in UB."""
    tBlk = R * n * 8
    ti   = 6 * (n + 8) * 4
    tw   = n * 4
    tm1  = 8 * 4
    tq   = 16 * 4
    tbkt = (16 * n * 2 + n * 2) * 4      # 16-col bkt block + 1 VB row
    tsm  = 2 * (12 * n + 80) * 4         # small-segment UB mirror
    total = tBlk + ti + tw + tm1 + tq + tbkt + tsm
    return {
        "tier": "B/C: %d-row block" % R, "n": n,
        "tAB_block": tBlk, "tI": ti, "tw": tw, "tM1": tm1, "tQ_placeholder": tq,
        "tBkt": tbkt, "tSmall": tsm,
        "total": total, "headroom": UB - total, "fits": total <= UB,
    }

def tri_dma(n, R):
    """3 passes per k (read for u; read+modify; write), staged R rows at a time."""
    return sum(3 * -(-(n - k - 1) // R) for k in range(0, n - 2))

def plan(n, R):
    a = (n + 31) // 32                        # aRows raised to 32
    out = tierBC(n, R)
    out.update({
        "tridiag_dma_rows": tri_dma(n, R),
        "bkt_dma": n + (n - 2),
        "a_copy_dma": a, "q_writeback_dma": a, "w_dma": 1, "small_mirror_dma": 1,
    })
    out["total_dma"] = (out["tridiag_dma_rows"] + out["bkt_dma"] + out["a_copy_dma"]
                        + out["q_writeback_dma"] + out["w_dma"] + out["small_mirror_dma"])
    old = 3 * (n * (n - 1) // 2 - 1)
    out["baseline_N200OPT_dma"] = old + n + (n - 2) + 2 * ((n + 7) // 8) + 2
    out["dma_reduction_x"] = round(out["baseline_N200OPT_dma"] / out["total_dma"], 2)
    return out

res = {
    "UB_usable": UB,
    "source": K,
    "tierA_boundary_sweep": [tierA(n) for n in (150, 151, 152, 153)],
    "tierB_n200": plan(200, 80),
    "tierC_n256": plan(256, 48),
    "n256_max_R": (UB - (6*(256+8)*4 + 256*4 + 32 + 64 + (16*256*2+256*2)*4
                         + 2*(12*256+80)*4)) // (256*8),
    "n200_max_R": (UB - (6*(200+8)*4 + 200*4 + 32 + 64 + (16*200*2+200*2)*4
                         + 2*(12*200+80)*4)) // (200*8),
}
print(json.dumps(res, indent=2, ensure_ascii=False))
