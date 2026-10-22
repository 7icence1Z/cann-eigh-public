#!/usr/bin/env python3
"""L-12 分派模型复算：b = idx, idx+step, ... ; step = GetBlockNum()。

模型 A（AIV_ONLY）：GetBlockNum() == SetBlockDim(used) == 实际 AIV 进程数。
模型 B（MIX）     ：GetBlockNum() == blockDim(used)，实际 AIV 进程数 = 2*blockDim。
统计每个 batch 被几个 blockIdx 处理（>1 即重复写）。
"""
import sys
from collections import defaultdict


def dispatch(batch, block_dim, aiv_procs, get_block_num):
    owners = defaultdict(list)
    for idx in range(aiv_procs):
        b = idx
        while b < batch:
            owners[b].append(idx)
            b += get_block_num
    return owners


def report(tag, batch, block_dim, aiv_procs, get_block_num):
    owners = dispatch(batch, block_dim, aiv_procs, get_block_num)
    dup = {b: idx for b, idx in owners.items() if len(idx) > 1}
    missing = [b for b in range(batch) if b not in owners]
    print(f"[{tag}] batch={batch} blockDim={block_dim} aiv_procs={aiv_procs} "
          f"GetBlockNum={get_block_num}")
    for b in range(batch):
        print(f"  b={b} owners={owners.get(b, [])}")
    print(f"  duplicate_batches={sorted(dup)} missing_batches={missing} "
          f"=> {'DUP' if dup else 'NO-DUP'}")
    return dup, missing


if __name__ == "__main__":
    # 场景 1/2/3：batch=3，used=min(3,cores)；AIV_ONLY（GetBlockNum == used == 实际核数）
    for cores in (3, 2, 1):
        used = min(3, cores)
        report(f"AIV_ONLY b3 c{cores}", 3, used, used, used)
    # 场景 4：batch=3，MIX：blockDim=3，AIV 实际 6，GetBlockNum 返回 3
    report("MIX b3 c3", 3, 3, 6, 3)
    # 场景 5：batch=6，MIX 反例（证明 batch>blockDim 时重复）
    report("MIX b6 c3", 6, 3, 6, 3)
    # 场景 6：batch=6，AIV_ONLY（对照）
    report("AIV_ONLY b6 c3", 6, 3, 3, 3)
