#!/usr/bin/env python3
# L-07 布局算术：证明"尾部脏数据 = AT 其它列残值"在布局上不成立
#   mMp = alignUp8(m)；列槽 = [j*mMp, (j+1)*mMp) float
#   尾部 = [m, mMp) ⊆ 本列槽；下一列从 (j+1)*mMp 开始，故尾部不含任何其它列数据。
import json

N = 16
rows = []
for m in range(32, 41):
    mp = (m + 7) // 8 * 8
    tail = mp - m
    rows.append(
        {
            "m": m,
            "alignUp8(m)": mp,
            "colBytes": mp * 4,
            "tail_floats": tail,
            "tail_bytes": tail * 4,
            "col_j_tail_range": f"[{m}, {mp}) of float slot [0, {mp})",
            "next_col_starts_at": (mp, "(= mMp，故尾部不外溢到下一列)"),
            "tail_inside_own_slot": m + tail == mp,
            "backsub_max_idx": N - 1,
            "tail_overlaps_backsub_idx": (m <= N - 1),
            "tCol_bytes": mp * 4 + 32,
            "tX_bytes": mp * 4 + 32,
        }
    )

out = {"n": N, "formula": "mMp=alignUp8(m); colBytes=mMp*4; InitBuffer(tCol/tX)=mMp*4+32", "rows": rows}
json.dump(out, open("/home/wzh/go/verimode3/instances/L-07/evidence/05_layout_table.json", "w"), ensure_ascii=False, indent=2)

print(f"{'m':>4} {'mMp':>4} {'colBytes':>9} {'tail_floats':>11} {'tail_bytes':>10} {'tail_overlaps_backsub(0..15)?':>30} {'UB(tX/tCol)=mMp*4+32':>21}")
for r in rows:
    print(
        f"{r['m']:>4} {r['alignUp8(m)']:>4} {r['colBytes']:>9} {r['tail_floats']:>11} {r['tail_bytes']:>10} "
        f"{str(r['tail_overlaps_backsub_idx']):>30} {r['tX_bytes']:>21}"
    )
print()
print("结论：m=33 时 mMp=40，每列尾部 7 floats（28B）；回代下标上界 = n-1 = 15，")
print("      尾部 [33,40) 与 [0,15] 无交集，且尾部永远落在本列槽 [j*40,(j+1)*40) 内（不含其它列数据）。")
