#!/usr/bin/env python3
"""VP-513 J5: 逐元素「位级」对拍两个 --dump 文件（%a 十六进制浮点，字面相等 = 位相等）。

用法：python3 cmp_dump_bitwise.py <dumpA> <dumpB>
判定：sol[*] / res[*] 的 got= 字段字面完全相等（%a 是位级无损表示，字面等 ⇒ 位等）。
退出码 0 = 全部逐位相同；1 = 有差异（打印前 10 个不同元素）。
"""
import sys

def parse(path):
    sol, res, hdr = [], [], []
    for ln in open(path, encoding="utf-8"):
        ln = ln.rstrip("\n")
        if ln.startswith("#"):
            hdr.append(ln)
            continue
        if ln.startswith("sol["):
            # sol[q] got=<hex> want=<hex>
            parts = ln.split()
            sol.append((parts[0], parts[1]))
        elif ln.startswith("res["):
            parts = ln.split()
            res.append((parts[0], parts[1]))
    return hdr, sol, res


def main(a, b):
    ha, sa, ra = parse(a)
    hb, sb, rb = parse(b)
    ok = True
    print(f"A={a}\nB={b}")
    print(f"A hdr={ha}")
    print(f"B hdr={hb}")
    if ha != hb:
        print("[warn] header 不同（shape/seed 不一致，比较无意义）")
        ok = False
    for name, xa, xb in (("sol", sa, sb), ("res", ra, rb)):
        n = min(len(xa), len(xb))
        bad = [i for i in range(n) if xa[i][1] != xb[i][1]]
        print(f"{name}: nA={len(xa)} nB={len(xb)}  逐位不同元素数={len(bad)}")
        if len(xa) != len(xb):
            ok = False
        for i in bad[:10]:
            print(f"  {name}[{i}] A={xa[i][1]} B={xb[i][1]}")
        if bad:
            ok = False
    print("VERDICT:", "BITWISE_IDENTICAL" if ok else "DIFF")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
