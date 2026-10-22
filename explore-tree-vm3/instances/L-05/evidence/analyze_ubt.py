#!/usr/bin/env python3
# L-05: 判据1/2 —— ubT 的 Rt 与索引上界，对 InitBuffer 容量做越界判定
# 依据 kernel 源码（submit/code/op_kernel/linalg_lstsq.cpp）：
#   L55  const uint32_t R = 8u;
#   L59  pipe.InitBuffer(tT, (alignUp8(R) * mN) * sizeof(float) + 32u);
#   L115 const uint32_t Rt = alignUp8(Re);
#   L118 ubT.SetValue(c * Rt + r, ubRow.GetValue(r * mN + c));
#   L125 DataCopyPad(mWs[atBase + c * mMp + i0], ubT[c * Rt], {1, Re*sizeof(float)});
# B 分支同理（L142/L145/L152）。mN=n, mK=k, mMp=alignUp8(m)。
import json
import sys


def align8(x: int) -> int:
    return (x + 7) & ~7


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 16   # mN
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4    # mK
    ms = [int(x) for x in (sys.argv[3:] or [32, 33])]

    R = 8
    # tT: alignUp8(R) * mN floats + 32B tail
    cap_bytes = align8(R) * n * 4 + 32
    cap_floats_total = cap_bytes // 4          # 136（含 32B 尾巴）
    cap_floats_layout = align8(R) * n          # 128（TBuf 实际请求的 float 数区）

    rows = []
    for Re in range(1, R + 1):
        Rt = align8(Re)
        # 写入 ubT 的最大下标：c in [0, mN-1], r in [0, Re-1]
        max_write = (n - 1) * Rt + (Re - 1)
        # DataCopyPad 源 ubT[c*Rt] 读取 Re 个 float ⇒ 最后一个被读下标
        max_read = (n - 1) * Rt + (Re - 1)
        # 假设的"正确"排布：如果 ubT 按 c*Rt 写而源用 c*Re（或反之）会错位；
        # 这里记录：源码源起点 == 写入起点，则 stride 一致
        src_stride = Rt                        # L125: ubT[c * Rt]
        wr_stride = Rt                         # L118: c * Rt + r
        max_b = (k - 1) * Rt + (Re - 1)        # B 分支（mK=4）
        # DataCopyPad 源起点 = ubT[c*Rt] ⇒ 字节偏移 c*Rt*4，需 32B 对齐
        src_off_bytes = (n - 1) * Rt * 4
        rows.append({
            "Re": Re,
            "Rt_alignUp8": Rt,
            "pad_gap": Rt - Re,
            "ubT_write_max_idx": max_write,
            "ubT_src_read_max_idx": max_read,
            "cap_floats_layout": cap_floats_layout,
            "cap_floats_with_tail": cap_floats_total,
            "over_capacity_layout": max(max_write, max_read) >= cap_floats_layout,
            "over_capacity_with_tail": max(max_write, max_read) >= cap_floats_total,
            "src_stride_equals_write_stride": src_stride == wr_stride,
            "src_start_byte_offset_last_col": src_off_bytes,
            "src_start_align32": (src_off_bytes % 32) == 0,
            "stride_if_assumption_c_Re": Re,
            "mismatch_if_src_stride_Re": (n - 1) * (Rt - Re),
            "B_branch_max_idx": max_b,
            "B_branch_over": max_b >= cap_floats_layout,
        })

    # GM 端（列主序）越界核对：mWs[c*mMp + i0] 写 Re 个 float
    gm = []
    for m in ms:
        mp = align8(m)
        worst = -1
        worst_meta = None
        for i0 in range(0, m, R):
            Re = min(R, m - i0)
            for c in range(n):
                idx = c * mp + i0 + Re - 1
                if idx > worst:
                    worst = idx
                    worst_meta = {"i0": i0, "Re": Re, "c": c}
        gm.append({
            "m": m,
            "mMp": mp,
            "blocks": [{"i0": i0, "Re": min(R, m - i0)} for i0 in range(0, m, R)],
            "last_block_Re": min(R, m - ((m - 1) // R) * R),
            "max_idx_written": worst,
            "col_region_floats": n * mp,
            "over": worst >= n * mp,
            "worst_meta": worst_meta,
        })

    out = {
        "source": "submit/code/op_kernel/linalg_lstsq.cpp L55/L59/L115-118/L125",
        "n_mN": n,
        "k_mK": k,
        "R": R,
        "alignUp8_R": align8(R),
        "tT_bytes_requested": cap_bytes,
        "cap_floats_layout": cap_floats_layout,
        "cap_floats_with_32B_tail": cap_floats_total,
        "rows": rows,
        "gm": gm,
        "verdict": {
            "any_over_capacity": any(r["over_capacity_layout"] for r in rows),
            "any_src_stride_mismatch": any(not r["src_stride_equals_write_stride"] for r in rows),
            "any_gm_over": any(g["over"] for g in gm),
        },
    }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
