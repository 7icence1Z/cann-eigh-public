# mResGm 索引表达式: mResGm[(uint64_t)b * (uint64_t)mK + (uint32_t)c]  (GlobalTensor<float>)
# 元素偏移 e(b,c) = b*k + c ; 字节偏移 B = 4*e (float=4B)


def rows(k, batch=2):
    out = []
    for b in range(batch):
        for c in range(k):
            e = b * k + c
            by = 4 * e
            out.append((b, c, e, by, by % 32, by % 32 == 0))
    return out


for k in (1, 2, 4, 8, 16):
    r = rows(k)
    bad = [x for x in r if not x[5]]
    print(f"k={k}: pairs={len(r)} aligned={len(r)-len(bad)} misaligned={len(bad)}")
    for b, c, e, by, m, ok in r:
        print(f"  b={b} c={c} elem_off={e:3d} byte_off={by:3d} byte%32={m:2d} {'OK' if ok else 'MISALIGNED'}")
    print(f"  -> {'CONFIRMED: 存在非 32B 对齐项' if bad else 'no misaligned item'}")
