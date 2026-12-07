#!/usr/bin/env python3
# [W571y-B2B3] 方案 0 的对拍副本：把回溯阶段的输出目标从 workspace 的 gmQ 直接改成 gV，
# 于是 :7621-7633 的整段"逐元素 GM 标量读 + 一条 DMA"变成恒等拷贝、可以整段删掉。
# 只写 ref\research\ 下的副本；work\w607 的 kernel 一个字节不动。
import hashlib, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "base"
DST = HERE / "v0"
FILES = ["linalg_eigh.cpp", "linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h"]

assert hashlib.md5((SRC / "linalg_eigh.cpp").read_bytes()).hexdigest() == "58dcfc508c1def90dc5311b3d8998aef"
if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)
for f in FILES:
    shutil.copyfile(SRC / f, DST / f)

p = DST / "linalg_eigh.cpp"
s = p.read_text(encoding="utf-8")
n_edits = 0


def rep(old, new, cnt=1):
    global s, n_edits
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new, cnt)
    n_edits += 1


# --- 1) 定义 gmOut（= gV 的裸指针），紧跟在 redGm 之后 ---
rep("""            __gm__ float* const redGm = gmQ + n * n;""",
    """            __gm__ float* const redGm = gmQ + n * n;
            // [W571y-B2B3 方案0] 回溯/Sign/Normalize 的输出目标直接是用户 V 的本 batch 切片，
            //   与 gV（:7365 SetGlobalBuffer(V + b*n*n, n*n)）同一块地址、同一行主序 n*n 布局。
            __gm__ float* const gmOut = reinterpret_cast<__gm__ float*>(V) + b * n * n;""")

# --- 2) M1DSolve2Gm 的 QoutGm 形参改指向 gmOut ---
rep("""                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ,""",
    """                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmOut,""")

# --- 3) 符号规范化 / M1DExactSmallRowMode 也改指向 gmOut ---
rep("                    float x = gmQ[i * n + c];", "                    float x = gmOut[i * n + c];")
rep("""                if (gmQ[pick * n + c] < 0.0f)
                    for (int64_t i = 0; i < n; ++i) gmQ[i * n + c] = -gmQ[i * n + c];""",
    """                if (gmOut[pick * n + c] < 0.0f)
                    for (int64_t i = 0; i < n; ++i) gmOut[i * n + c] = -gmOut[i * n + c];""")
rep("                M1DExactSmallRowMode(srcA, gmQ, W, n, uplo);",
    "                M1DExactSmallRowMode(srcA, gmOut, W, n, uplo);")

# --- 4) 删掉整段 B2（:7621-7633）---
OLD_B2 = """            {
                DataCopyExtParams cpRow(1, (uint32_t)(n * 4), 0, 0, 0);
                for (int64_t r = 0; r < n; ++r) {
                    for (int64_t c = 0; c < n; ++c) {
                        Q.SetValue(c, gmQ[r * n + c]);
                    }
                    SetFlag<HardEvent::S_MTE3>(evt1);
                    WaitFlag<HardEvent::S_MTE3>(evt1);
                    DataCopyPad(gV[r * n], Q, cpRow);
                    SetFlag<HardEvent::MTE3_S>(evt1);
                    WaitFlag<HardEvent::MTE3_S>(evt1);
                }
            }"""
NEW_B2 = """            {
                // [W571y-B2B3 方案0] 原来这里是 n 行 × (n 次 GM 标量读 + 1 条 DataCopyPad
                //   + 2 对 SetFlag/WaitFlag)。回溯已经把同一批逐位相同的值写进 gV，
                //   所以这一段是恒等拷贝，整段删除：省 n^2 = 65 536 次 GM 标量读、
                //   n^2 次 UB 标量写、n = 256 条 DataCopyPad、512 对 flag。
                //   同步尾部保留（下一 batch 的 A 写入要等前面的 MTE3 落地）。
                SetFlag<HardEvent::MTE3_S>(evt1);
                WaitFlag<HardEvent::MTE3_S>(evt1);
            }"""
rep(OLD_B2, NEW_B2)

p.write_text(s, encoding="utf-8")
print(f"[v0] edits={n_edits} md5={hashlib.md5(p.read_bytes()).hexdigest()}")
