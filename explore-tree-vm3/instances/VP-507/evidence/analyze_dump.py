#!/usr/bin/env python3
"""VP-507 J4：解析 harness --dump 输出，逐元素对比 V228-去置0（prev）与 V507。
   要点：nk-1 = n*k-1 必须 err/lim 下降；其它元素 err 不得变大。"""
import re, sys, os

D = "/tmp/vm3-VP-507-dump"


def load(path):
    sol, err = {}, {}
    meta = {}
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


rows = []
for m_, n_ in ((128, 64), (192, 96)):
    tag = f"{m_}x{n_}"
    meta_b, sol_b, err_b = load(f"{D}/dump_base_{tag}.txt")
    meta_p, sol_p, err_p = load(f"{D}/dump_prev_{tag}.txt")
    meta_v, sol_v, err_v = load(f"{D}/dump_v507_{tag}.txt")
    nk1 = int(meta_p["n"]) * int(meta_p["k"]) - 1
    print(f"\n===== shape m={m_} n={n_} k=4  (len={len(err_p)}, nk-1={nk1}) =====")
    print(f"  nk-1  prev : err={err_p[nk1][0]:.6e} lim={err_p[nk1][1]:.6e} ratio={err_p[nk1][2]:.6f}")
    print(f"  nk-1  v507 : err={err_v[nk1][0]:.6e} lim={err_v[nk1][1]:.6e} ratio={err_v[nk1][2]:.6f}")
    print(f"  nk-1  base : err={err_b[nk1][0]:.6e} ratio={err_b[nk1][2]:.6f}  (置0版，仅供参考)")
    worst_p = max(err_p.items(), key=lambda kv: kv[1][2])
    worst_v = max(err_v.items(), key=lambda kv: kv[1][2])
    print(f"  worst prev : idx={worst_p[0]} ratio={worst_p[1][2]:.6f}  (nk-1? {worst_p[0]==nk1})")
    print(f"  worst v507 : idx={worst_v[0]} ratio={worst_v[1][2]:.6f}  (nk-1? {worst_v[0]==nk1})")
    # 除 nk-1 外逐元素
    same = better = worse = 0
    worse_list = []
    bit_same = 0
    for i in sorted(err_p):
        if i == nk1:
            continue
        if sol_p[i][0] == sol_v[i][0]:
            bit_same += 1
        ep, ev = err_p[i][0], err_v[i][0]
        if ev == ep:
            same += 1
        elif ev < ep:
            better += 1
        else:
            worse += 1
            worse_list.append((i, ep, ev))
    print(f"  除 nk-1 外 {len(err_p)-1} 个元素：位相同 {bit_same}，err 相同 {same}，更小 {better}，更大 {worse}")
    if worse_list:
        worse_list.sort(key=lambda t: -(t[2] - t[1]))
        print("  变大的前 8 个（idx, err_prev, err_v507, 倍数）：")
        for i, ep, ev in worse_list[:8]:
            print(f"    idx={i:4d}  {ep:.6e} -> {ev:.6e}  x{ev/max(ep,1e-300):.3f}  "
                  f"(ratio {err_p[i][2]:.4f} -> {err_v[i][2]:.4f})")
    rows.append((tag, len(err_p) - 1, err_p[nk1][2], err_v[nk1][2],
                 worst_p[1][2], worst_v[1][2], better, same, worse, bit_same))

print("\n===== 汇总（margin = err/lim） =====")
print("shape      | nk-1 prev | nk-1 v507 | 全局worst prev | 全局worst v507 | 其它: better/same/worse | 位同")
for r in rows:
    print(f"{r[0]:10s} | {r[2]:9.6f} | {r[3]:9.6f} | {r[4]:14.6f} | {r[5]:14.6f} | "
          f"{r[6]:3d}/{r[7]:3d}/{r[8]:3d} | {r[9]}")
