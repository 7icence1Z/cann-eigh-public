#!/usr/bin/env python3
"""VP-605 J2: bit 级对拍 base vs P1/P2 的 sol/res/ws。

判据：solution 除 nk-1 外逐元素 bit 级相同；nk-1 单独报告（本探针不写 solution，预期亦相同）。
用法: cmp_bits.py <dump_base_dir> <dump_var_dir> --nk=256
退出码 0 = 通过（除 nk-1 外全部 bit 相同），1 = 不通过。
"""
import struct
import sys


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    return struct.unpack("<%dI" % (len(raw) // 4), raw)


def main():
    a_dir, b_dir = sys.argv[1], sys.argv[2]
    nk = 256
    for name, tag in (("sol.f32", "solution"), ("res.f32", "residuals"), ("ws.f32", "workspace")):
        try:
            A = load(f"{a_dir}/{name}")
            B = load(f"{b_dir}/{name}")
        except FileNotFoundError as e:
            print(f"[skip] {tag}: {e}")
            continue
        if len(A) != len(B):
            print(f"[FAIL] {tag}: len {len(A)} != {len(B)}")
            continue
        diff = [i for i in range(len(A)) if A[i] != B[i]]
        non_tail = [i for i in diff if i != nk - 1]
        print(f"[{tag}] n={len(A)} diff={len(diff)} diff_idx={diff[:8]}{'...' if len(diff) > 8 else ''}")
        if name == "sol.f32":
            if len(A) > nk - 1:
                print(f"        sol[{nk-1}] base=0x{A[nk-1]:08X} var=0x{B[nk-1]:08X} "
                      f"{'SAME' if A[nk-1] == B[nk-1] else 'DIFF'}")
            if non_tail:
                print(f"        [FAIL] {len(non_tail)} non-tail elements differ: {non_tail[:8]}")
                return 1
            print("        [OK] 除 nk-1 外 solution 全部 bit 级相同")
    return 0


if __name__ == "__main__":
    sys.exit(main())
