#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 DMA-LOAD-1 变体：把载入段的「每元素 2 次 GM 标量写」砍成 1 次。

依据（2026-10-20 夜平台实测）
----------------------------
完整版 tc5 = 74.3 ms，A1（只载入）= 74.6 ms，A2 = 74.6，A3 = 75.1
⇒ 载入段占 ≈100%，其余全部 < 1 ms（噪声内）。

载入段（linalg_eigh.cpp 的 n>50 GM 分支）：
    for i for j:
        aij = ...                              // 1 次 GM 标量读
        tf_set(tGm, AB+i*n+j, tf_mk(aij));     // 内部写 gm[2*idx] 和 gm[2*idx+1]
                                               // ⇒ 2 次 GM 标量写（第二个恒为 0）
n=200 时共 40000×(1读+2写) = 120000 次串行 GM 标量访问，实测 74.6 ms。

本变体做两处改动（单变量）
-------------------------
1. 载入前用 zFloats 大小的 UB 缓冲把 AB 槽区的物理 lo 面**批量清零**
   （float 下标 [2*AB, 2*(AB+n²))，即 80000 个 float，20 次连续 DMA）
2. 循环里改为直接写 hi：tGm.gm[2*idx] = aij，不再写 lo

预期
----
74.6 ms → ~45 ms（约 1.65×）。更重要的是它给出**读写比**：
    原式  R + 2W = 74.6
    新式  R +  W = T
⇒   W = 74.6 − T,  R = 2T − 74.6
读写各自多大，决定下一步走「UB 转置」还是「跨步列收集」。

同时把 EIGH_STOP_AT 置 0 ⇒ 变体是**完整算法**，不再是消融桩，精度有机会真 Pass。
"""
import argparse
import shutil
import sys
from pathlib import Path

# 载入段入口
RE_SRC = "            const __gm__ float* srcA = reinterpret_cast<const __gm__ float*>(Agm) + b * n * n;"

# 单元素写：hi + lo
RE_TFSET = "                    tf_set(tGm, AB + i * n + j, tf_mk(aij));"

ZERO_BLOCK = r"""            const __gm__ float* srcA = reinterpret_cast<const __gm__ float*>(Agm) + b * n * n;
            // [DMA-LOAD-1] AB 槽区的物理 lo 面（float 下标 2*idx+1，恒为 0）一次性批量清零。
            // 之后逐元素只写 hi（gm[2*idx]），把每元素 2 次 GM 标量写砍成 1 次。
            {
                LocalTensor<float> uz = tZ.Get<float>();
                for (int64_t z = 0; z < zFloats; ++z) uz.SetValue(z, 0.0f);
                SetFlag<HardEvent::S_MTE3>(evt1);
                WaitFlag<HardEvent::S_MTE3>(evt1);
                GlobalTensor<float> gZ;
                const int64_t zTotal = 2 * n * n;          // AB=0 ⇒ [0, 2n²)
                gZ.SetGlobalBuffer((__gm__ float*)wsB + 2 * AB, zTotal);
                int64_t zOff = 0;
                while (zOff < zTotal) {
                    const int64_t zCnt = ((zTotal - zOff) < zFloats) ? (zTotal - zOff) : zFloats;
                    DataCopyExtParams cpZ(1, (uint32_t)(zCnt * 4), 0, 0, 0);
                    DataCopyPad(gZ[zOff], uz, cpZ);
                    zOff += zCnt;
                }
                // 关键：等清零 DMA 全部落地，否则它会把随后写入的 hi 覆盖成 0
                SetFlag<HardEvent::MTE3_S>(evt1);
                WaitFlag<HardEvent::MTE3_S>(evt1);
            }"""

HI_SET = "                    tGm.gm[2 * (AB + i * n + j)] = aij;   // [DMA-LOAD-1] 只写 hi，lo 已批量清零"


def patch(text: str) -> str:
    hits = []

    # 1) EIGH_STOP_AT 1 -> 0（关掉全部消融截断，恢复完整算法）
    for old, new in (("#define EIGH_STOP_AT 1", "#define EIGH_STOP_AT 0"),):
        assert text.count(old) >= 1, "找不到 %s" % old
        text = text.replace(old, new, 1)
        hits.append("EIGH_STOP_AT 1 -> 0（完整算法）")

    # 2) 新增 zFloats 常量（放在 UB 守卫之前）
    anchor = "    if (n > 200 || ((aUbFloats + qUbFloats + n + m1Floats) * 4"
    assert text.count(anchor) == 1, "UB 守卫锚点不唯一/缺失"
    text = text.replace(
        anchor,
        "    const int64_t zFloats = 4096;   // [DMA-LOAD-1] lo 面清零用的 UB 缓冲（16KB）\n" + anchor,
        1,
    )
    hits.append("新增 zFloats = 4096")

    # 3) UB 守卫把 zFloats 计入预算
    old_g = "(aUbFloats + qUbFloats + n + m1Floats) * 4"
    new_g = "(aUbFloats + qUbFloats + n + m1Floats + zFloats) * 4"
    assert text.count(old_g) == 1, "UB 预算表达式不唯一"
    text = text.replace(old_g, new_g, 1)
    hits.append("UB 守卫计入 zFloats")

    # 4) TBuf 声明 + InitBuffer
    old_d = "    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI;"
    assert text.count(old_d) == 1
    text = text.replace(old_d, "    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tZ;", 1)
    old_i = "    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));"
    assert text.count(old_i) == 1
    text = text.replace(
        old_i,
        old_i + "\n    pipe.InitBuffer(tZ, zFloats * sizeof(float));   // [DMA-LOAD-1]",
        1,
    )
    hits.append("新增 TBuf tZ 并 InitBuffer(4096 float)")

    # 5) 载入段：插入批量清零
    assert text.count(RE_SRC) == 1, "srcA 锚点不唯一/缺失"
    text = text.replace(RE_SRC, ZERO_BLOCK, 1)
    hits.append("载入段前插入 lo 面批量清零")

    # 6) 单元素写：tf_set（2 次写）-> 只写 hi（1 次写）
    assert text.count(RE_TFSET) == 1, "tf_set 锚点不唯一/缺失"
    text = text.replace(RE_TFSET, HI_SET, 1)
    hits.append("tf_set(2 次 GM 写) -> gm[2*idx] 单次写")

    return text, hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="基线目录（含 linalg_eigh.cpp 等 4 个文件）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = Path(args.base).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    src = base / "linalg_eigh.cpp"
    raw = src.read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")

    text, hits = patch(text)

    (out / "linalg_eigh.cpp").write_bytes(
        (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")
    )
    for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h", "op_host_linalg_eigh.cpp"):
        shutil.copy2(base / f, out / f)

    lines = len(text.splitlines())
    print("=== DMA-LOAD-1 变体已生成 ===")
    print("  基线 : %s" % base)
    print("  输出 : %s" % out)
    print("  行数 : %d" % lines)
    print("")
    print("=== 改动 ===")
    for h in hits:
        print("  - " + h)
    print("")
    print("=== 旁证检查 ===")
    assert text.count("tGm.gm[2 * (AB + i * n + j)] = aij;") == 1
    assert text.count("tf_set(tGm, AB + i * n + j") == 0
    assert text.count("zFloats") == 6, text.count("zFloats")
    assert text.count("#define EIGH_STOP_AT 0") == 1
    assert text.count("HardEvent::MTE3_S>(evt1)") >= 2, "缺清零后的落地同步"
    print("  OK  旧 tf_set 调用已消除")
    print("  OK  zFloats 出现 6 处（定义/守卫/InitBuffer/清零循环/三元两处）")
    print("  OK  EIGH_STOP_AT = 0")
    print("  OK  清零 DMA 后有 MTE3->S 落地同步")
    return 0


if __name__ == "__main__":
    sys.exit(main())
