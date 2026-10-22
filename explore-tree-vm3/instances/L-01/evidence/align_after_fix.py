# 修法前后 GM 写起始地址对齐对比
# 旧：k 次写，地址 = 4*(b*k + c)   -> c 维度逐元素
# 新：1 次写，地址 = 4*(b*k)        -> batch 起点单次搬 k 个 float


def table(k, batch=3):
    old_bad = new_bad = 0
    print(f"k={k}:")
    for b in range(batch):
        o_addr = 4 * (b * k)          # 旧写法中 c=0 的那次
        n_addr = 4 * (b * k)
        old = [4 * (b * k + c) for c in range(k)]
        ob = sum(1 for a in old if a % 32)
        nb = 1 if n_addr % 32 else 0
        old_bad += ob
        new_bad += nb
        cond = "32B-OK" if n_addr % 32 == 0 else "MISALIGNED(%dB)" % (n_addr % 32)
        print(f"  b={b}: 旧写 {len(old)} 次 首址={old[0]:4d}B 非对齐次数={ob}/{k}"
              f" | 新写 1 次 首址={n_addr:4d}B %32={n_addr % 32:2d} {cond}")
    print(f"  合计：旧非对齐 {old_bad} 次 -> 新非对齐 {new_bad} 次"
          f"（新写法仅在 b*k%8!=0 的 batch 上残留 1 次）")
    print()


for k in (1, 2, 4, 8, 16):
    table(k)
