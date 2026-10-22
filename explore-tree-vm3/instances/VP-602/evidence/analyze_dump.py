#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VP-602 分析：dump 对比（J2 逐元素 bit 级 / J3 Δ 量级 / J5 判读表数据）。

用法: python3 analyze_dump.py <dump_dir> [shape_tag ...]
"""
import os
import re
import struct
import sys

DUMP = sys.argv[1] if len(sys.argv) > 1 else "/tmp/vm3-VP-602-dump/out/dump"
TAGS = sys.argv[2:] or None

SOL_RE = re.compile(r"^sol\[(\d+)\] got=(\S+) want=(\S+)$")
ERR_RE = re.compile(r"^err\[(\d+)\] err=(\S+) lim=(\S+) ratio=(\S+)$")
RES_RE = re.compile(r"^res\[(\d+)\] got=(\S+) want=(\S+)$")
CFG_RE = re.compile(r"^# m=(\d+) n=(\d+) k=(\d+) batch=(\d+)")


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def load(path):
    got, want, err, res, cfg = {}, {}, {}, {}, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            m = CFG_RE.match(line)
            if m:
                cfg = dict(m=int(m.group(1)), n=int(m.group(2)), k=int(m.group(3)),
                           batch=int(m.group(4)))
                continue
            m = SOL_RE.match(line)
            if m:
                got[int(m.group(1))] = float.fromhex(m.group(2))
                want[int(m.group(1))] = float.fromhex(m.group(3))
                continue
            m = ERR_RE.match(line)
            if m:
                err[int(m.group(1))] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
                continue
            m = RES_RE.match(line)
            if m:
                res[int(m.group(1))] = (float.fromhex(m.group(2)), float.fromhex(m.group(3)))
    return got, want, err, res, cfg


def find(tag):
    # dump_<name>_<tag>.txt
    out = {}
    for f in sorted(os.listdir(DUMP)):
        if not f.endswith(".txt"):
            continue
        m = re.match(r"dump_(\w+?)_(.+)\.txt$", f)
        if not m:
            continue
        name, t = m.group(1), m.group(2)
        if t == tag:
            out[name] = load(os.path.join(DUMP, f))
    return out


def main():
    tags = TAGS
    if not tags:
        tags = sorted({re.match(r"dump_(\w+?)_(.+)\.txt$", f).group(2)
                       for f in os.listdir(DUMP)
                       if f.endswith(".txt") and re.match(r"dump_(\w+?)_(.+)\.txt$", f)})
    print("| shape | nk-1 idx | 变体 | nk-1 got | nk-1 golden | err/lim | bad_sol | 除 nk-1 外 bit diff vs base | vs b2 |")
    print("|---|---|---|---|---|---|---|---|---|")
    for tag in tags:
        d = find(tag)
        if "base" not in d:
            print("[warn] missing base for", tag)
            continue
        base = d["base"]
        nk1 = base[4]["n"] * base[4]["k"] - 1
        for name in ("base", "b2", "A", "B"):
            if name not in d:
                continue
            got, want, err, res, cfg = d[name]
            n = cfg["n"] * cfg["k"]
            # 与 base / b2 的非 nk-1 逐元素 bit 比较
            def bitdiff(ref):
                if ref not in d:
                    return "n/a"
                rg = d[ref][0]
                if set(rg) != set(got):
                    return "SIZE-MISMATCH"
                bad = [i for i in got if i != nk1 and f32bits(got[i]) != f32bits(rg[i])]
                return "%d/%d" % (len(bad), n - 1) if bad else "0/%d OK" % (n - 1)
            e = err.get(nk1, (float("nan"), float("nan"), float("nan")))
            print("| %s | %d | %s | %.9g | %.9g | %.6g | %d | %s | %s |" % (
                tag, nk1, name, got.get(nk1, float("nan")), want.get(nk1, float("nan")),
                e[2], sum(1 for i in err if err[i][2] > 1.0), bitdiff("base"), bitdiff("b2")))
        # J3：Δ 量级
        if "A" in d and "b2" in d:
            a = d["A"][0].get(nk1, 0.0)
            b2 = d["b2"][0].get(nk1, 0.0)
            bb = d["B"][0].get(nk1, 0.0) if "B" in d else float("nan")
            g = d["b2"][1].get(nk1, 0.0)
            tol = 1e-4 + 1e-4 * abs(g)
            dA = abs(a - b2)
            dB = abs(bb - b2)
            base_err = abs(b2 - g)
            print("  - Δ_2f = |A-b2| = %.6g ; Δ_f64 = |B-b2| = %.6g ; tol(1e-4+1e-4|g|) = %.6g ; "
                  "base_err=|b2-g| = %.6g ; 2f 相对改善 = %.3fx ; err/lim: b2=%.6g A=%.6g B=%.6g"
                  % (dA, dB, tol, base_err,
                     (base_err / dA) if dA > 0 else float("inf"),
                     base_err / tol, abs(a - g) / tol, abs(bb - g) / tol))
    # residuals 变化
    print()
    print("| shape | res bit diff A vs base | res bit diff A vs b2 |")
    print("|---|---|---|")
    for tag in tags:
        d = find(tag)
        if not all(k in d for k in ("base", "b2", "A")):
            continue
        def rdiff(ref):
            r1 = d["A"][3]
            r0 = d[ref][3]
            bad = [i for i in r1 if f32bits(r1[i][0]) != f32bits(r0[i][0])]
            return "idx=%s" % bad if bad else "identical"
        print("| %s | %s | %s |" % (tag, rdiff("base"), rdiff("b2")))


if __name__ == "__main__":
    main()
