#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_ablation.py — 生成 eigh 大 n 路径的四级消融变体（单变量：只差一个常量）

背景：平台不回传 stdout（`eigh/CHANGELOG.md` L281），所以拿不到 kernel PRINTF。
      消融法用平台回传的 per-case `time` 反推各段成本：把 n=200 依次截断在不同阶段，
      相邻两级的 time 差 = 该段成本。

四级：
  A1 = A 载入完即停
  A2 = + 三对角化（M1DTriag）
  A3 = + dstedc 数值链（M1DScaleAndDlaed0）
  A4 = + 回溯（M1DBacktransformGm），不做 MGS、不写回

两条硬约束（来源 `eigh/CHANGELOG.md`）：
  L913  任一大 n case 缺 prof ⇒ 整批 12 case 全换成同一条 FileNotFoundError
        ⇒ n=256 一律 return（guard 由 n>256 收紧到 n>200），避免被 n=256 连坐。
  L903  「GM 访问 1.65µs/次」实测只有 0.15µs/次 ⇒ 本实验只做时间反推，不预设原因。

设计要点：截断只在 n>128 生效 ⇒ n≤128 的 8 个 case 行为完全不变，
既保住这些 case 的通过状态，又充当「消融隔离性」的对照组（它们的 time 应与基线一致）。

用法:
    python gen_ablation.py --base <largen目录> --out <输出父目录>
    python gen_ablation.py --verify-only
"""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── 精确替换串（每处必须恰好命中 1 次，否则中止）────────────────────────────
REPL = []

# 1) 顶部插入 STOP_AT 宏
REPL.append((
    "using namespace AscendC;\n",
    "using namespace AscendC;\n"
    "\n"
    "// [W28-ABL-A@K@] 平台消融：n>200 直接 return（防 n=256 超时连坐整批），\n"
    "//   n=200 在 EIGH_STOP_AT 指定的阶段截断。1=载入后 2=三对角化后 3=dstedc后 4=回溯后。\n"
    "#define EIGH_STOP_AT @K@\n",
))

# 2) guard：n>256 收紧到 n>200
REPL.append((
    "    if (n > 256 || ((aUbFloats + qUbFloats + n + m1Floats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {\n",
    "    if (n > 200 || ((aUbFloats + qUbFloats + n + m1Floats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {\n",
))

# 3) M1DSolve2Gm 返回类型 void -> int32_t
REPL.append((
    "__aicore__ inline void M1DSolve2Gm(",
    "__aicore__ inline int32_t M1DSolve2Gm(",
))

# 4) M1DSolve2Gm 体内插入三处截断
#    注意：必须带 n > 128 守卫。该函数同时服务 n=64（n>50 的 GM 路径），
#    若无守卫会把 n=64 一起截断，破坏「n≤128 原样不动」的对照前提。
REPL.append((
    "    M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);\n"
    "    M1DScaleAndDlaed0(t, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,\n"
    "                      IW, IQ, IX, IC, IP, CT, CB, SBt);\n"
    "    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);\n"
    "    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);\n"
    "}\n",
    "    M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);\n"
    "#if EIGH_STOP_AT == 2\n"
    "    if (n > 128) {\n"
    "        return 0;   // 消融 A2：三对角化完即停\n"
    "    }\n"
    "#endif\n"
    "    M1DScaleAndDlaed0(t, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,\n"
    "                      IW, IQ, IX, IC, IP, CT, CB, SBt);\n"
    "#if EIGH_STOP_AT == 3\n"
    "    if (n > 128) {\n"
    "        return 0;   // 消融 A3：dstedc 数值链完即停\n"
    "    }\n"
    "#endif\n"
    "    for (int64_t i = 0; i < n; ++i) Wout.SetValue(i, tf_get(t, DB + (i + 1)).hi);\n"
    "    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);\n"
    "#if EIGH_STOP_AT == 4\n"
    "    if (n > 128) {\n"
    "        return 0;   // 消融 A4：回溯完即停（不做 MGS、不写回）\n"
    "    }\n"
    "#endif\n"
    "    return 1;\n"
    "}\n",
))

# 5) 调用点：A1 在调用前截断；A2/A3/A4 看返回值决定是否继续
REPL.append((
    "            for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);\n"
    "            M1DSolve2Gm(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,\n"
    "                        SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ);\n"
    "            PostMGSAndNormalizeColsGm(gmQ, n);\n",
    "            for (int64_t j = 0; j < 6 * (n + 8); ++j) it.SetValue(j, 0);\n"
    "#if EIGH_STOP_AT == 1\n"
    "            if (n > 128) {\n"
    "                return;   // 消融 A1：A 载入完即停\n"
    "            }\n"
    "#endif\n"
    "            if (M1DSolve2Gm(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,\n"
    "                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ) == 0) {\n"
    "                return;   // 消融 A2/A3/A4：提前结束，不再 MGS / 写回\n"
    "            }\n"
    "            PostMGSAndNormalizeColsGm(gmQ, n);\n",
))

EXTRA_FILES = ["op_host_linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"]


def sha(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def balance(t):
    return t.count("{") - t.count("}")


def make_variant(base, out, k):
    src = Path(base) / "linalg_eigh.cpp"
    raw = src.read_bytes()

    # 行尾必须原样保留：仓库是 core.autocrlf=true，基线文件是 CRLF。
    # 若用 read_text()/write_text() 会把 CRLF 归一成 LF，导致变体除预期改动外
    # 还差一个行尾，"只差一个常量" 的前提就不成立（md5 也会整体漂移）。
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8")
    if crlf:
        text = text.replace("\r\n", "\n")
    base_text = text                      # 仅供自检对比

    base_md5 = hashlib.md5(raw).hexdigest()
    for old, new in REPL:
        n = text.count(old)
        if n != 1:
            raise SystemExit(f"❌ A{k}: 替换锚点命中 {n} 次（应为 1）:\n---\n{old[:120]}...\n---")
        text = text.replace(old, new.replace("@K@", str(k)))

    # 生成后自检
    assert "EIGH_STOP_AT" in text
    assert f"#define EIGH_STOP_AT {k}" in text
    assert text.count("M1DSolve2Gm(") == 2, "M1DSolve2Gm 应只有 1 定义 + 1 调用"
    # 四处截断都必须带 n>128 守卫：A1 在调用点，A2/A3/A4 在函数内。
    # 少一个就意味着 n=64 会被误截断，对照组失效。
    assert text.count("n > 128") == 4, f"n>128 守卫应为 4 处，实为 {text.count('n > 128')}"
    assert balance(text) == balance(base_text), "花括号净差变了"
    # PRINTF 计数必须与基线一致（基线本就有 1 处 EIGHPROBE，不许新增、也不许删）
    assert text.count("PRINTF") == base_text.count("PRINTF"), \
        f"PRINTF 计数变了（基线 {base_text.count('PRINTF')} → 现 {text.count('PRINTF')}）"

    out_bytes = text.replace("\n", "\r\n").encode("utf-8") if crlf else text.encode("utf-8")
    if crlf:
        assert out_bytes.count(b"\n") == out_bytes.count(b"\r\n"), "行尾被破坏（出现裸 LF）"

    dst = Path(out) / f"w28-abl-A{k}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    (dst / "linalg_eigh.cpp").write_bytes(out_bytes)
    for f in EXTRA_FILES:
        shutil.copy2(Path(base) / f, dst / f)

    print(f"  A{k}: {dst.name:<14} kernel md5 {sha(dst / 'linalg_eigh.cpp')}  "
          f"{len(text.splitlines()):>5} 行  行尾 {'CRLF' if crlf else 'LF'}  (基线 {base_md5[:8]})")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", help="基线目录（应为 20261016-m2-dwfix-largen）")
    ap.add_argument("--out", help="输出父目录")
    ap.add_argument("--levels", default="1,2,3,4")
    a = ap.parse_args()

    if not a.base or not a.out:
        ap.error("需要 --base 和 --out")

    base = Path(a.base)
    lvl = [int(x) for x in a.levels.split(",")]
    print(f"基线: {base}")
    print(f"基线 kernel md5: {sha(base / 'linalg_eigh.cpp')}  （应为 7d09e488c881cd4b4f3c4f0ba86d7e21）")
    print(f"生成 {len(lvl)} 个变体 → {a.out}\n")
    for k in lvl:
        make_variant(base, a.out, k)
    print(f"\n✅ 完成。四级只差 `#define EIGH_STOP_AT k` 一个常量（其余逐字节相同）。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
