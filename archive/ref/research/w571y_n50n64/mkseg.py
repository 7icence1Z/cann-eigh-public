# -*- coding: utf-8 -*-
"""给 kernel 副本插入 SEGP(k) 分段标记（只写 ref\\research\\w571y_n50n64\\var\\seg\\）。
源：var\\linalg_eigh.cpp（md5 b86cd8ebb3b0f99c0c34ebd1340d87e1，= 在榜 pkgB1 版）
"""
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "var" / "linalg_eigh.cpp"
DST = HERE / "var" / "seg"
DST.mkdir(parents=True, exist_ok=True)

text = SRC.read_text(encoding="utf-8", errors="surrogateescape")
h = hashlib.md5(text.encode("utf-8", errors="surrogateescape")).hexdigest()
assert h == "b86cd8ebb3b0f99c0c34ebd1340d87e1", f"源 md5 不符: {h}"

MACRO = """#if defined(EIGH_SEGPROF)
#define SEGP(k) do { if (::HsStatsOn()) { ::HsCtx().phase = (k); } } while (0)
#else
#define SEGP(k) do { } while (0)
#endif
"""

# 每条 = (锚点, 替换文本)
EDITS = [
    # 宏定义
    ("constexpr bool    kSmallUb        = true;",
     MACRO + "\nconstexpr bool    kSmallUb        = true;"),
    # SEG 0：Process 里进 M1DALineSolve 之前
    ("                M1DALineSolve(Sm, SmU, Q, W, gA, gV, n, uplo);",
     "                SEGP(0);\n                M1DALineSolve(Sm, SmU, Q, W, gA, gV, n, uplo);"),
    # SEG 1：S0FillUb（含 pad!=n 的 Duplicate）
    ("        if (!M1DS0VecMirror(pad, n, vst) || pad != n) {",
     "        SEGP(1);\n        if (!M1DS0VecMirror(pad, n, vst) || pad != n) {"),
    # SEG 2：RowBatchInit #1
    ("    M1DRowBatchInit(Sm, SmU, pad, mr, RBR, RBC, RB8, EVENT_ID6);",
     "    SEGP(2);\n    M1DRowBatchInit(Sm, SmU, pad, mr, RBR, RBC, RB8, EVENT_ID6);"),
    # SEG 3：正向 tridiag 扫程（锚点带上 RowBatchInit 的 unique 标志表达式）
    ("((pad == vst) && (n != 64)) || !((pad % 8) == 0 && pad <= 64));\n    }\n\n"
     "    for (int64_t k = 0; k + 2 < n; ++k) {",
     "((pad == vst) && (n != 64)) || !((pad % 8) == 0 && pad <= 64));\n    }\n\n"
     "    SEGP(3);\n    for (int64_t k = 0; k + 2 < n; ++k) {"),
    # SEG 4：扫程后标量回读
    ("    dS[n - 2] = Sm.GetValue(tA + (n - 2) * pad + (n - 2));",
     "    SEGP(4);\n    dS[n - 2] = Sm.GetValue(tA + (n - 2) * pad + (n - 2));"),
    # SEG 5：Sturm（λ）
    ("        lamOk = M1DSturmMultiSec(",
     "        SEGP(5);\n        lamOk = M1DSturmMultiSec("),
    # SEG 6：Invit
    ("            M1DALineInvit(Sm, SmU, Vp, n, pad, vst, dQ, eQ, lamS, TAB, RBR, RBC, RBV, mr);",
     "            SEGP(6);\n            M1DALineInvit(Sm, SmU, Vp, n, pad, vst, dQ, eQ, lamS, TAB, RBR, RBC, RBV, mr);"),
    # SEG 7：InvitOrth
    ("                fastIt = M1DALineInvitOrth(",
     "                SEGP(7);\n                fastIt = M1DALineInvitOrth("),
    # SEG 8：SmallQL 兜底（特征向量）
    ("            M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, true);",
     "            SEGP(8);\n            M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, true);"),
    # SEG 9：reorder TransData(Z->Vp)
    ("        const int64_t rep  = vst / 8;",
     "        SEGP(9);\n        const int64_t rep  = vst / 8;"),
    # SEG 10：反向反射子累加（形成 Q）
    ("    for (int64_t k = n - 3; k >= 0; --k) {\n        const float tk = tS[k];",
     "    SEGP(10);\n    for (int64_t k = n - 3; k >= 0; --k) {\n        const float tk = tS[k];"),
    # SEG 11：Wt 标量回写
    ("    for (int64_t i = 0; i < n; ++i) { Wt.SetValue(i, dS[ord[i]]); }",
     "    SEGP(11);\n    for (int64_t i = 0; i < n; ++i) { Wt.SetValue(i, dS[ord[i]]); }"),
    # SEG 12：S6 符号归一
    ("        const int64_t SG = R0;",
     "        SEGP(12);\n        const int64_t SG = R0;"),
    # SEG 13：写 gV
    ("    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);",
     "    SEGP(13);\n    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);"),
]

for anchor, rep in EDITS:
    c = text.count(anchor)
    if c != 1:
        raise SystemExit(f"锚点出现 {c} 次（需 1）：{anchor[:60]!r}")
    text = text.replace(anchor, rep, 1)

for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"):
    shutil.copy2(HERE / "var" / f, DST / f)
(DST / "linalg_eigh.cpp").write_text(text, encoding="utf-8", errors="surrogateescape")
print("wrote", DST / "linalg_eigh.cpp")
for i, ln in enumerate(text.split("\n"), 1):
    if "SEGP(" in ln and "define" not in ln:
        print(i, ln.strip())
