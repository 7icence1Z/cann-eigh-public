#!/usr/bin/env python3
"""VP-501 J4 分析：不匹配元素的位置分布 + cond 扫描 + 签名匹配度。

输入: match_table.json（主集，cond=1e3）
输出: analysis.json / 屏幕表

用法: python3 analyze.py [match_table.json]
"""
import json
import sys

import numpy as np


def load(path="match_table.json"):
    return json.load(open(path))


def position_stats(mt):
    """每个候选：不匹配元素在 (i=n-1 最后一行 / c=k-1 最后一列 / nk-1) 上的分布。"""
    out = {}
    for g in mt["groups"]:
        n, k, total = g["n"], g["k"], g["total"]
        for nm, rec in g["per_candidate"].items():
            o = out.setdefault(nm, dict(n_mismatch=0, total=0, last_row=0, last_col=0,
                                        last_elem=0, per_group=[]))
            o["n_mismatch"] += rec["n_mismatch"]
            o["total"] += total
            for idx in rec["mismatch_flat"]:
                b, rem = divmod(idx, n * k)
                i, c = divmod(rem, k)
                if i == n - 1:
                    o["last_row"] += 1
                if c == k - 1:
                    o["last_col"] += 1
                if idx == b * n * k + n * k - 1:
                    o["last_elem"] += 1
            o["per_group"].append([g["key"], rec["n_mismatch"], total])
    for nm, o in out.items():
        o["frac_last_row"] = o["last_row"] / max(1, o["n_mismatch"])
        o["frac_last_col"] = o["last_col"] / max(1, o["n_mismatch"])
    return out


def signature_table(mt, plat=None):
    """对每个候选，按 total 给出匹配数；与平台签名并列。"""
    rows = []
    for g in mt["groups"]:
        if g["extra"]:
            continue
        row = dict(key=g["key"], total=g["total"], cond_max=g["cond_max"])
        for nm, rec in g["per_candidate"].items():
            row[nm] = rec["match"]
        rows.append(row)
    return rows


def main(path="match_table.json"):
    mt = load(path)
    pos = position_stats(mt)
    print("== 不匹配位置分布（全部 25 组，cond=1e3 满布）==")
    print(f"{'cand':32s} {'mism':>6s} {'total':>6s} {'lastrow%':>8s} {'lastcol%':>8s} {'nk-1':>5s}")
    for nm, o in pos.items():
        print(f"{nm:32s} {o['n_mismatch']:6d} {o['total']:6d} "
              f"{100*o['frac_last_row']:7.1f}% {100*o['frac_last_col']:7.1f}% {o['last_elem']:5d}")
    print("\n== 每 shape 的失配数（主集 3 seed）==")
    by_shape = {}
    for nm, o in pos.items():
        for key, nmis, total in o["per_group"]:
            by_shape.setdefault((key.split("_")[0], total), {}).setdefault(nm, []).append(nmis)
    for (sid, total), d in sorted(by_shape.items()):
        print(f"{sid:8s} total={total:5d} " + " ".join(
            f"{nm.split('_')[0]}={d[nm]}" for nm in d))
    json.dump(dict(position=pos, by_shape={f"{k[0]}_{k[1]}": v for k, v in by_shape.items()}),
              open("analysis_position.json", "w"), indent=1)
    print("\nwrote analysis_position.json")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "match_table.json")
