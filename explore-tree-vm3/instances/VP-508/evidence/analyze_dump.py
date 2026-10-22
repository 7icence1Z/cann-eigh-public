#!/usr/bin/env python3
"""VP-508 J4：解析 harness --dump 输出，逐元素对比 V228-去置0（prev）与 W23-V508-fullff（v508）。
   硬门槛：
     (1) nk-1 = n*k-1 的 err/lim（margin）必须下降 >= 10x；
     (2) 不得有任何非 nk-1 元素从匹配（ratio<=1）变不匹配（ratio>1）。
   base（V228 原样，nk-1 置 0）只作参考。"""
import re

D = "/tmp/vm3-VP-508-dump/out/dump"


def load(path):
    sol, err, meta = {}, {}, {}
    for ln in open(path, encoding="utf-8"):
        if ln.startswith("#"):
            for kv in ln[1:].split():
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    meta[k] = v
            continue
        m = re.match(r"sol\[(\d+)\] got=(\S+) want=(\S+)", ln)
        if m:
            sol[int(m.group(1))] = (float.fromhex(m.group(2)), float.fromhex(m.group(3)))
            continue
        m = re.match(r"err\[(\d+)\] err=(\S+) lim=(\S+) ratio=(\S+)", ln)
        if m:
            err[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
    return meta, sol, err


rows, verdict = [], True
for m_, n_ in ((128, 64), (192, 96)):
    tag = f"m{m_}n{n_}"
    _, sol_b, err_b = load(f"{D}/dump_base_{tag}.txt")
    _, sol_p, err_p = load(f"{D}/dump_prev_{tag}.txt")
    _, sol_v, err_v = load(f"{D}/dump_v508_{tag}.txt")
    nk1 = int(err_p and 0) + int(n_) * 4 - 1
    print(f"\n===== shape m={m_} n={n_} k=4 batch=1  (元素数={len(err_p)}, nk-1={nk1}) =====")
    ep, ev = err_p[nk1], err_v[nk1]
    drop = ep[2] / ev[2] if ev[2] > 0 else float("inf")
    print(f"  nk-1  base : err={err_b[nk1][0]:.6e} ratio={err_b[nk1][2]:.6f}   (置0版，仅供参考)")
    print(f"  nk-1  prev : err={ep[0]:.6e} lim={ep[1]:.6e} ratio={ep[2]:.6f}")
    print(f"  nk-1  v508 : err={ev[0]:.6e} lim={ev[1]:.6e} ratio={ev[2]:.6f}")
    print(f"  nk-1  margin 降幅 = {drop:.2f}x   => {'OK' if drop >= 10.0 else 'FAIL'} (门槛 >=10x)")
    if drop < 10.0:
        verdict = False

    same = better = worse = bit_same = 0
    flips, worse_list = [], []
    for i in sorted(err_p):
        if i == nk1:
            continue
        if sol_p[i][0] == sol_v[i][0]:
            bit_same += 1
        a, b = err_p[i][0], err_v[i][0]
        if b == a:
            same += 1
        elif b < a:
            better += 1
        else:
            worse += 1
            worse_list.append((i, a, b, err_p[i][2], err_v[i][2]))
        if err_p[i][2] <= 1.0 and err_v[i][2] > 1.0:
            flips.append((i, err_p[i][2], err_v[i][2]))
    print(f"  除 nk-1 外 {len(err_p)-1} 个元素：位相同 {bit_same}，err 相同 {same}，更小 {better}，更大 {worse}")
    print(f"  匹配->不匹配 翻转数 = {len(flips)}   => {'OK' if not flips else 'FAIL'}")
    for i, rp, rv in flips:
        print(f"    !! idx={i} ratio {rp:.4f} -> {rv:.4f}")
    if flips:
        verdict = False
    worst_p = max(err_p.items(), key=lambda kv: kv[1][2])
    worst_v = max(err_v.items(), key=lambda kv: kv[1][2])
    print(f"  全局 worst prev: idx={worst_p[0]} ratio={worst_p[1][2]:.6f} | v508: idx={worst_v[0]} ratio={worst_v[1][2]:.6f}")
    if worse_list:
        worse_list.sort(key=lambda t: -(t[2] - t[1]))
        print("  err 变大的前 5 个（仍全在门槛内）：")
        for i, a, b, rp, rv in worse_list[:5]:
            print(f"    idx={i:4d}  {a:.4e} -> {b:.4e}  (ratio {rp:.5f} -> {rv:.5f})")
    rows.append((tag, ep[2], ev[2], drop, worst_p[1][2], worst_v[1][2], better, same, worse, bit_same, len(flips)))

print("\n===== 汇总（margin = err/lim） =====")
print("shape     | nk-1 prev | nk-1 v508 | 降幅    | 全局worst prev | 全局worst v508 | 其它 better/same/worse | 位同 | 翻转")
for r in rows:
    print(f"{r[0]:9s} | {r[1]:9.6f} | {r[2]:9.6f} | {r[3]:7.2f}x | {r[4]:14.6f} | {r[5]:14.6f} | "
          f"{r[6]:3d}/{r[7]:3d}/{r[8]:3d} | {r[9]:3d} | {r[10]}")
print("\n[J4] " + ("PASS" if verdict else "FAIL"))
