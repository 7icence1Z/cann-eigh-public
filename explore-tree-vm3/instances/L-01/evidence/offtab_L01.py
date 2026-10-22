import json

# kernel 表达式（修法前）：mResGm[(uint64_t)b * (uint64_t)mK + (uint32_t)c]
# kernel 表达式（修法后）：mResGm[(uint64_t)b * (uint64_t)mK]  —— 每 batch 一次 DMA
# GlobalTensor<float> 的 [] 是【元素】偏移；地址 = residuals_base + 4*off 字节
BASE_STATES = {"base%32=0 (真机 aclrtMalloc 512B 对齐)": 0,
               "base%32=16 (本地 GmAlloc 实测, evidence/sim_fixed_k4_b1.log)": 16}


def rows(k, batch):
    out = []
    for b in range(batch):
        for c in range(k):
            out.append((b, c, b * k + c, 4 * (b * k + c)))
    return out


def aligned(byte, base_mod):
    return (base_mod + byte) % 32 == 0


res = {"expression_before": "mResGm[(uint64_t)b*(uint64_t)mK + (uint32_t)c]  (per-element DMA)",
       "expression_after": "mResGm[(uint64_t)b*(uint64_t)mK]  (one DMA per batch, blockLen=k*4B)",
       "byte_addr": "residuals_base + 4*(b*k+c)  [before]; residuals_base + 4*(b*k) [after]",
       "k4_table": [], "summary": {}, "after_table": []}

lines = []
lines.append("修法前：k=4, b=0/1, 逐元素 DataCopyPad(1 float)")
lines.append(" b  c  elem_off  byte_off | base%32=0 -> addr%32 | base%32=16 -> addr%32")
for b, c, e, by in rows(4, 2):
    lines.append(f" {b}  {c}  {e:>6}  {by:>7} | {(0+by)%32:>6} {'ALIGNED' if aligned(by,0) else 'MISALIGNED':>9} "
                 f"| {(16+by)%32:>6} {'ALIGNED' if aligned(by,16) else 'MISALIGNED':>9}")
    res["k4_table"].append({"b": b, "c": c, "elem_off": e, "byte_off": by,
                            "addr_mod32_base0": (0 + by) % 32,
                            "addr_mod32_base16": (16 + by) % 32})

for k in (1, 2, 4, 8, 16, 64):
    for batch in (1, 2):
        rs = rows(k, batch)
        mis0 = [r for r in rs if not aligned(r[3], 0)]
        mis16 = [r for r in rs if not aligned(r[3], 16)]
        # 修法后：每 batch 一次写，起点 4*b*k
        after = [(b, 4 * b * k) for b in range(batch)]
        amis0 = [a for a in after if not aligned(a[1], 0)]
        res["summary"][f"k={k},batch={batch}"] = {
            "before_rows": len(rs), "before_misaligned_base0": len(mis0),
            "before_misaligned_base16": len(mis16),
            "after_writes": len(after), "after_misaligned_base0": len(amis0),
            "after_b_offsets_bytes": after,
        }

lines.append("")
lines.append("修法后：每 batch 一次 DMA，起点字节偏移 4*b*k")
for k in (1, 2, 4, 8, 16, 64):
    for batch in (1, 2, 4):
        after = [(b, 4 * b * k) for b in range(batch)]
        bad = [a for a in after if not aligned(a[1], 0)]
        lines.append(f" k={k:<2} batch={batch}: 写次数={len(after)} 偏移B={[a[1] for a in after]} "
                     f"base%32=0 非对齐={len(bad)}")
        res["after_table"].append({"k": k, "batch": batch,
                                   "byte_offsets": [a[1] for a in after],
                                   "misaligned_base0": [a[1] for a in bad]})

text = "\n".join(lines)
print(text)
print()
print("判决：修法前 k=4,b=0 有 3/4 非对齐（base%32=0 时 c=0 对齐）；b=1 在 base%32=0 时 4/4 非对齐、")
print("      在 base%32=16 时 3/4 非对齐 ⇒ 任何 base 口径下都存在非对齐项")
print("      修法后 base%32=0 且 (b*k)%8==0 时全部对齐；b=0 恒成立")
open('/home/wzh/go/verimode3/instances/L-01/evidence/resid_offsets.txt', 'w').write(text + "\n")
json.dump(res, open('/home/wzh/go/verimode3/instances/L-01/evidence/resid_offsets.json', 'w'), indent=1)
