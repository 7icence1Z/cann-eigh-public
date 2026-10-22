#!/usr/bin/env python3
"""L-04: tSol 容量 vs 写入字节 的数值仿真。

公式来源（源码 linalg_lstsq.cpp:64）:
    pipe.InitBuffer(tSol, (mN * mK + 7u) / 8u * 32u + 32u);
写入来源（同文件 :271 SetValue 索引, :279 DataCopyPad(mSolGm[solBase], ubSol, cpS)）:
    cpS = mN * mK * sizeof(float)  => 读 mN*mK*4 字节
    SetValue 索引最大 = (mN-1)*mK + (mK-1) = mN*mK - 1  => 写 [(mN*mK-1)*4, mN*mK*4)

结论判定：alloc < need ?  ("假设成立" : "假设被证伪")
"""
import json
import sys

U32 = 2 ** 32


def alloc_bytes(n: int, k: int) -> int:
    """C 语义：uint32 乘法，再 (x+7)/8*32+32，全为 uint32 运算。"""
    nk = (n * k) % U32
    x = (nk + 7) % U32
    x = (x // 8) * 32
    return (x + 32) % U32


def need_bytes(n: int, k: int) -> int:
    """n*k*4（mN*mK*sizeof(float)，sizeof(float)=4）。"""
    return (n * k) * 4


def row(n, k, tag=""):
    a = alloc_bytes(n, k)
    nd = need_bytes(n, k)
    return {
        "tag": tag,
        "n": n,
        "k": k,
        "n*k": n * k,
        "nk_mod8": (n * k) % 8,
        "alloc_bytes": a,
        "need_bytes": nd,
        "alloc-minus-need": a - nd,
        "alloc_lt_need": a < nd,
        "alloc_over_need_pct": round(100.0 * (a - nd) / nd, 3) if nd else None,
        "wasted_bytes_vs_32B_aligned_need": a - ((nd + 31) // 32 * 32),
    }


def main():
    # 平台 5 档 (n,k)：来自 local/numpy_ref.py SHAPES（G1/G2b/G2a/G3b/G3a，k 恒为 4）
    plat = [(16, 4, "G1"), (64, 4, "G2b"), (96, 4, "G2a"), (256, 4, "G3b"), (384, 4, "G3a")]
    # 非 8 倍数的边界档（判据 2）
    odd = [(1, 1, "B_m1n1"), (1, 4, "B_n1"), (48, 1, "B_k1"), (64, 64, "B_k64"), (3, 3, "synth3x3")]

    rows_plat = [row(n, k, t) for n, k, t in plat]
    rows_odd = [row(n, k, t) for n, k, t in odd]

    # 穷举：所有 1<=n,k<=2048 是否有 alloc < need（含 uint32 溢出点附近单独查）
    viol = []
    for n in range(1, 2049):
        for k in range(1, 2049):
            if alloc_bytes(n, k) < need_bytes(n, k):
                viol.append((n, k))

    # uint32 溢出区（n*k 接近/超过 2^32 时 C 代码会回绕，理论越界点）
    ovf = []
    for n, k in [(65536, 65536), (70000, 70000), (1 << 20, 1 << 12), (1 << 16, 1 << 16 + 1)]:
        a = alloc_bytes(n, k)
        nd = need_bytes(n, k)
        ovf.append({"n": n, "k": k, "n*k": n * k, "alloc_u32": a, "need_bytes": nd,
                    "alloc_lt_need": a < nd, "note": "uint32 回绕区，超出平台 shape 上限"})

    out = {
        "source": "/tmp/vm3-L-04/lstsq/submit/code/op_kernel/linalg_lstsq.cpp:64 (InitBuffer tSol), :271 (SetValue), :279 (DataCopyPad 读 mN*mK*4)",
        "formula": "alloc = ((n*k+7)/8)*32 + 32 ; need = n*k*4",
        "platform_5": rows_plat,
        "non_multiple_of_8": rows_odd,
        "exhaustive_1_2048_violations": viol,
        "exhaustive_range": "n=1..2048, k=1..2048",
        "uint32_overflow_probe": ovf,
        "hypothesis_alloc_lt_need_anywhere_in_range": bool(viol),
    }
    jpath = sys.argv[1] if len(sys.argv) > 1 else "tsol_sim.json"
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("\n[表格] 平台 5 档")
    print(f"{'tag':<7}{'n':>6}{'k':>5}{'n*k':>8}{'%8':>5}{'alloc':>9}{'need':>9}{'alloc-need':>12}{'alloc<need':>12}")
    for r in rows_plat:
        print(f"{r['tag']:<7}{r['n']:>6}{r['k']:>5}{r['n*k']:>8}{r['nk_mod8']:>5}"
              f"{r['alloc_bytes']:>9}{r['need_bytes']:>9}{r['alloc-minus-need']:>12}{str(r['alloc_lt_need']):>12}")

    print("\n[表格] n*k 非 8 倍数 / 边界档")
    print(f"{'tag':<7}{'n':>6}{'k':>5}{'n*k':>8}{'%8':>5}{'alloc':>9}{'need':>9}{'alloc-need':>12}{'alloc<need':>12}")
    for r in rows_odd:
        print(f"{r['tag']:<7}{r['n']:>6}{r['k']:>5}{r['n*k']:>8}{r['nk_mod8']:>5}"
              f"{r['alloc_bytes']:>9}{r['need_bytes']:>9}{r['alloc-minus-need']:>12}{str(r['alloc_lt_need']):>12}")

    print(f"\n[穷举] n,k in 1..2048 满足 alloc<need 的 (n,k) 个数 = {len(viol)}")
    print(f"[结论] 假设（alloc < need）在平台 shape 范围内 = {out['hypothesis_alloc_lt_need_anywhere_in_range']}")


if __name__ == "__main__":
    main()
