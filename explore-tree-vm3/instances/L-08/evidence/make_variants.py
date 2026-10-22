#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""make_variants.py — L-08 决定性实验：生成 ubC 清零的对照变体 + 补丁

变体设计（判据 3「若污染则给修法并仿真 PASS」的前置：先证伪/证实污染本体）
  V-base    原样，ubC 清零语句齐全（L292-293 外层 + L295-297 每列内层）
  V-noclear 删除**全部** ubC 清零语句 —— 即假设声称的「未清零」状态
  V-dirty   V-noclear 之上，在进入 residuals 段前把 ubC[0..mA-1] 全填 1e30
            （对「跨段遗留脏值」的最大化模拟；若仍 PASS，则段 5 完全不依赖 UB 残留）

产物落 --outdir。同时写出 patch.diff（V-noclear 相对 V-base 的 unified diff）。
"""
import argparse
import difflib
import pathlib
import re

# 块 A：段 5 入口的外层清零（L291-293）
BLOCK_A = """            for (uint32_t i = mN; i < mA; ++i) {
                ubC.SetValue(i, 0.0f);          // ubC 作累加器
            }
"""

# 块 B：段 5 每列 c 的内层清零（L295-297）
BLOCK_B = """                for (uint32_t i = mN; i < mA; ++i) {
                    ubC.SetValue(i, 0.0f);
                }
"""

DIRTY_INJECT = """            // [L-08 变体注入] 最大化「跨段遗留脏值」：把 ubC 全量填 1e30
            for (uint32_t i = 0; i < mA; ++i) { ubC.SetValue(i, 1.0e30f); }
"""


def build_variants(src: str):
    n_a = src.count(BLOCK_A)
    n_b = src.count(BLOCK_B)
    if n_a != 1 or n_b != 1:
        raise SystemExit("[error] 锚点不唯一: BLOCK_A=%d BLOCK_B=%d" % (n_a, n_b))

    base = src
    noclear = src.replace(BLOCK_A, "").replace(BLOCK_B, "")

    anchor = "        if (mA > mN) {\n"
    if noclear.count(anchor) != 1:
        raise SystemExit("[error] 段 5 入口锚点不唯一: %d" % noclear.count(anchor))
    dirty = noclear.replace(anchor, anchor + DIRTY_INJECT)

    return {"base": base, "noclear": noclear, "dirty": dirty}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--outdir", required=True)
    a = ap.parse_args()
    outdir = pathlib.Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    src = pathlib.Path(a.src).read_text(encoding="utf-8")
    variants = build_variants(src)

    for name, text in variants.items():
        p = outdir / ("linalg_lstsq.%s.cpp" % name)
        p.write_text(text, encoding="utf-8")
        print("[write] %s (%d bytes)" % (p, len(text)))

    diff = difflib.unified_diff(
        variants["base"].splitlines(keepends=True),
        variants["noclear"].splitlines(keepends=True),
        fromfile="a/linalg_lstsq.cpp", tofile="b/linalg_lstsq.cpp", n=3)
    dp = outdir / "patch.diff"
    dp.write_text("".join(diff), encoding="utf-8")
    print("[write] %s" % dp)

    # 自检：base 里 ubC.SetValue(i, 0.0f) 计数 == 2；noclear 里 == 0；dirty 里 == 0 但有 1e30 注入
    for name, text in variants.items():
        z = len(re.findall(r"ubC\.SetValue\(i, 0\.0f\)", text))
        d = len(re.findall(r"ubC\.SetValue\(i, 1\.0e30f\)", text))
        print("[check] %-8s  ubC.SetValue(i,0.0f)=%d  ubC.SetValue(i,1e30f)=%d" % (name, z, d))


if __name__ == "__main__":
    main()
