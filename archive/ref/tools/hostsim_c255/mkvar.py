# -*- coding: utf-8 -*-
"""mkvar.py -- 从 var_orig 生成诊断用变体（只改本地副本，绝不提交）。

用法：
  py -3 mkvar.py R8 R24 R32 noPMGS pmgs2
每次生成 variants 目录 var_<name>/（三个文件），替换规则写在 PATCHES 里。
"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "var_orig"
FILES = ("linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h")

PMGS = "    if (sub == 0) PostMGSAndNormalizeColsGm(QoutGm, n);"
ALMGS = "                PostMGSAndNormalizeCols(Q, n);"

PATCHES = {
    "R8": [("constexpr int64_t kSturmRound = 16;", "constexpr int64_t kSturmRound = 8;")],
    "R12": [("constexpr int64_t kSturmRound = 16;", "constexpr int64_t kSturmRound = 12;")],
    "R24": [("constexpr int64_t kSturmRound = 16;", "constexpr int64_t kSturmRound = 24;")],
    "R32": [("constexpr int64_t kSturmRound = 16;", "constexpr int64_t kSturmRound = 32;")],
    "noPMGS": [(PMGS, "    if (false && sub == 0) PostMGSAndNormalizeColsGm(QoutGm, n);")],
    "pmgs2": [(PMGS, "    if (sub == 0) { PostMGSAndNormalizeColsGm(QoutGm, n);\n"
                      "                    PostMGSAndNormalizeColsGm(QoutGm, n); }")],
    "pmgs4": [(PMGS, "    if (sub == 0) { for (int _q = 0; _q < 4; ++_q) PostMGSAndNormalizeColsGm(QoutGm, n); }")],
    "noMGS64": [(ALMGS, "                if (false) PostMGSAndNormalizeCols(Q, n);")],
    "R8noMGS64": [("constexpr int64_t kSturmRound = 16;", "constexpr int64_t kSturmRound = 8;"),
                  (ALMGS, "                if (false) PostMGSAndNormalizeCols(Q, n);")],
    "R8noPMGS": [("constexpr int64_t kSturmRound = 16;", "constexpr int64_t kSturmRound = 8;"),
                 (PMGS, "    if (false && sub == 0) PostMGSAndNormalizeColsGm(QoutGm, n);")],
}


def main():
    names = sys.argv[1:] or list(PATCHES)
    for nm in names:
        if nm not in PATCHES:
            print("unknown patch %s (have %s)" % (nm, ",".join(PATCHES)))
            continue
        dst = HERE / ("var_" + nm)
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir()
        for f in FILES:
            shutil.copy2(SRC / f, dst / f)
        txt = (dst / "linalg_eigh.cpp").read_text(encoding="utf-8")
        for old, new in PATCHES[nm]:
            cnt = txt.count(old)
            if cnt != 1:
                print("!! %s: 锚点出现 %d 次：%r" % (nm, cnt, old[:60]))
            txt = txt.replace(old, new)
        (dst / "linalg_eigh.cpp").write_text(txt, encoding="utf-8")
        print("built %s" % dst.name)


if __name__ == "__main__":
    main()
