#!/usr/bin/env python3
"""VP-507 J4（补充）：高条件数 regime 的 prev vs v507 逐元素对比。"""
import re

D = "/tmp/vm3-VP-507-dump"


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


cases = [("192x96", 10000), ("192x96", 1000), ("128x64", 10000), ("192x96", 100), ("128x64", 100)]
print("shape    cond   | nk-1 ratio prev -> v507 | nk-1 err prev -> v507 | worst prev -> v507 | 其它 better/same/worse | 位同")
for tag, cond in cases:
    try:
        _, sol_p, err_p = load(f"{D}/dump_prev_{tag}_c{cond}.txt" if cond != 100 else f"{D}/dump_prev_{tag}.txt")
        _, sol_v, err_v = load(f"{D}/dump_v507_{tag}_c{cond}.txt" if cond != 100 else f"{D}/dump_v507_{tag}.txt")
    except FileNotFoundError as e:
        print(f"{tag} c{cond}: 缺 dump ({e.filename})")
        continue
    nk1 = len(err_p) - 1
    wp = max(err_p.items(), key=lambda kv: kv[1][2])
    wv = max(err_v.items(), key=lambda kv: kv[1][2])
    better = same = worse = bitsame = 0
    for i in sorted(err_p):
        if i == nk1:
            continue
        if sol_p[i][0] == sol_v[i][0]:
            bitsame += 1
        if err_v[i][0] == err_p[i][0]:
            same += 1
        elif err_v[i][0] < err_p[i][0]:
            better += 1
        else:
            worse += 1
    print(f"{tag:8s} {cond:<6d} | {err_p[nk1][2]:.6f} -> {err_v[nk1][2]:.6f} | "
          f"{err_p[nk1][0]:.4e} -> {err_v[nk1][0]:.4e} | {wp[1][2]:.4f}(idx{wp[0]}) -> {wv[1][2]:.4f}(idx{wv[0]}) | "
          f"{better}/{same}/{worse} | {bitsame}")
    if wp[0] == nk1 or wv[0] == nk1:
        print(f"         ^ 最坏元素包含 nk-1: prev_worst_is_nk1={wp[0]==nk1} v507_worst_is_nk1={wv[0]==nk1}")
