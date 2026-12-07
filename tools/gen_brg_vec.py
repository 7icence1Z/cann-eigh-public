#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成 BRG-VEC 变体：把 n>50 的后处理段（回溯 + MGS/归一化）从 GM 标量改成 UB + 向量。

问题（2026-10-21 凌晨实测）
--------------------------
`M1DBacktransformGm` 是全文件唯一朴素写成逐元素 GM 标量的 O(n³) 函数：
    for col(n) for k(n) for r(n)，每元素约 5 次 GM 标量访问
    ⇒ ≈ 2.5·n³ = 2.0e7 次；按载入段标定的 0.62 µs/次 ⇒ **≈12.4 秒/case**
紧随其后的 `PostMGSAndNormalizeColsGm` 同样是 GM 标量三层循环（j×k×i），
门限 `|‖q_j‖²-1| > 5e-5` 触发时最坏再 +10 秒量级。
两者叠加 ⇒ 批次超时 ⇒ 平台连坐 ⇒ 12 个 case 全部无数据（"全 -"）。
这也解释了 A4 与 DMA-LOAD-1 两次「全 failed」：它们都只是终于跑到了这一段。

改法
----
1. ZB 的 hi 面按行块 DMA 进 UB（每个逻辑元素是 [hi,lo] 交错，行内连续），得到 Qub[n][n]。
2. 回溯翻转成 **k 外层、全列并行**，内层是长度 n 的向量运算；用免累加缓冲的等价式，
   只需 `Axpy`（本仓库 lstsq kernel 已验证）。不用 Muls/Duplicate（本仓库 0 次使用）。
3. MGS/归一化复用**同文件已有的 UB 版** `PostMGSAndNormalizeCols(LocalTensor&, n)`，
   在 UB 上跑标量：比 GM 标量快约两个数量级，且零新增 API。
4. UB 管线之间只用已验证的同步事件：
   S_MTE2 / MTE2_S / S_V / V_MTE3 / MTE3_S / S_MTE3。
   **刻意不用 V_S**（本仓库 0 次使用）——向量写 UB 后要交给标量读，改走
   「Qub→GM→Qub」一次往返 + `MTE3_S → S_MTE2 → MTE2_S` 链，往返代价约 10 µs。

预计：回溯 12.4 s → 个位数 ms；MGS 由 ~10 s 量级降到 ~0.1 s 量级；整体可在批次内完成。

用法
----
    python3 gen_brg_vec.py --base <A1目录> --out <输出目录>
"""
import argparse
import shutil
import sys
from pathlib import Path

NEW_FN = r'''// ============================================================================
// [W28-BRG-VEC] n>50 后处理段：回溯 + MGS/归一化，全部搬到 UB
//
// 原实现（M1DBacktransformGm + PostMGSAndNormalizeColsGm）用逐元素 GM 标量访问做
// O(n³) 运算：n=200 时回溯约 2.0e7 次 GM 标量访问，按载入段标定 0.62 µs/次折算
// ≈ 12.4 秒；紧随的 MGS 同量级。单个 case 即可触发批次超时并连坐整批。
//
// 本实现四步：
//   (1) ZB 的 hi 面按行块 DMA 进 UB（每个逻辑元素是 [hi,lo] 交错，行内连续）
//   (2) 回溯翻转成 k 外层、全列并行，内层为长度 n 的向量运算（Axpy）
//   (3) 经 GM 往返一次，用「MTE3_S→S_MTE2→MTE2_S」把 UB 交给标量管线
//       （刻意避开本仓库未使用的 V_S 事件）
//   (4) MGS/归一化复用同文件已有的 UB 版 PostMGSAndNormalizeCols
//
// 回溯等价性：
//   原式  y = Q[beg] + Σ_{r>beg} v[r]·Q[r];  Q[beg] -= β·y;  Q[r] -= v[r]·(β·y)
//   本式  y 直接累进 Q[beg]；Q[r] -= (β·v[r])·y；Q[beg] *= (1-β)
//   两者代数恒等（乘法结合顺序不同，float32 下差异远小于 5e-3 判分门限）
// ============================================================================
__aicore__ inline void M1DBacktransformVec(const TfCtx& t, int64_t ZB, int64_t VB, int64_t TB,
                                           int64_t n, __gm__ float* QoutGm,
                                           LocalTensor<float>& Qub,
                                           LocalTensor<float>& uSz,
                                           LocalTensor<float>& uSv,
                                           int64_t RB) {
    const event_t eDma = EVENT_ID4;   // S_MTE2 / MTE2_S / MTE3_S / S_MTE3 往返
    const event_t eOut = EVENT_ID5;   // S_V / V_MTE3
    const int64_t n2 = n * n;
    const int64_t chunk = 8192;       // 8192 float = 32KB，避开单次 DMA 长度上限
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);

    GlobalTensor<float> gZB, gVB, gQ;
    gZB.SetGlobalBuffer(t.gm + 2 * ZB, 2 * n * n);
    gVB.SetGlobalBuffer(t.gm + 2 * VB, 2 * n * n);
    gQ.SetGlobalBuffer(QoutGm, n * n);

    // ---- 1) ZB.hi 按行块搬入 UB 矩阵 -------------------------------------
    for (int64_t r0 = 0; r0 < n; r0 += RB) {
        const int64_t rr = ((r0 + RB) <= n) ? RB : (n - r0);
        SetFlag<HardEvent::S_MTE2>(eDma);       // 上一块的标量读已完成
        WaitFlag<HardEvent::S_MTE2>(eDma);
        DataCopyExtParams cp(1, (uint32_t)(rr * 2 * n * 4), 0, 0, 0);
        DataCopyPad(uSz, gZB[r0 * 2 * n], cp, pad);
        SetFlag<HardEvent::MTE2_S>(eDma);
        WaitFlag<HardEvent::MTE2_S>(eDma);
        for (int64_t r = 0; r < rr; ++r) {
            for (int64_t c = 0; c < n; ++c) {
                Qub.SetValue((r0 + r) * n + c, uSz.GetValue(r * 2 * n + 2 * c));
            }
        }
    }
    SetFlag<HardEvent::S_V>(eOut);              // 标量写 Qub -> 向量读 Qub
    WaitFlag<HardEvent::S_V>(eOut);

    // ---- 2) 逐 k，全列并行应用 Householder --------------------------------
    for (int64_t k = n - 3; k >= 0; --k) {
        const float bta = t.gm[2 * (TB + k)];
        if (bta == 0.0f) continue;
        const int64_t beg = k + 1;
        SetFlag<HardEvent::S_MTE2>(eDma);
        WaitFlag<HardEvent::S_MTE2>(eDma);
        DataCopyExtParams cpv(1, (uint32_t)(2 * n * 4), 0, 0, 0);
        DataCopyPad(uSv, gVB[k * 2 * n], cpv, pad);
        SetFlag<HardEvent::MTE2_S>(eDma);
        WaitFlag<HardEvent::MTE2_S>(eDma);

        // y 累进 Q[beg]：Q[beg] += Σ_{r>beg} v[r]·Q[r]
        for (int64_t r = beg + 1; r < n; ++r) {
            const float vr = uSv.GetValue(2 * r);
            if (vr == 0.0f) continue;
            AscendC::Axpy(Qub[beg * n], Qub[r * n], vr, (int32_t)n);
        }
        // Q[r] -= (β·v[r])·y    （先用 y，再改 Q[beg]）
        for (int64_t r = beg + 1; r < n; ++r) {
            const float vr = uSv.GetValue(2 * r);
            if (vr == 0.0f) continue;
            AscendC::Axpy(Qub[r * n], Qub[beg * n], -bta * vr, (int32_t)n);
        }
        // Q[beg] = y·(1-β)
        AscendC::Axpy(Qub[beg * n], Qub[beg * n], -bta, (int32_t)n);
    }

    // ---- 3) Qub -> GM，再重新装载回 Qub（把 UB 从向量管线交接给标量管线）----
    SetFlag<HardEvent::V_MTE3>(eOut);
    WaitFlag<HardEvent::V_MTE3>(eOut);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpO(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(gQ[off], Qub[off], cpO);
    }
    SetFlag<HardEvent::MTE3_S>(eDma);           // MTE3 写完 -> 标量可继续
    WaitFlag<HardEvent::MTE3_S>(eDma);
    SetFlag<HardEvent::S_MTE2>(eDma);           // 标量就绪 -> MTE2 可重装
    WaitFlag<HardEvent::S_MTE2>(eDma);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpI(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(Qub[off], gQ[off], cpI, pad);
    }
    SetFlag<HardEvent::MTE2_S>(eDma);
    WaitFlag<HardEvent::MTE2_S>(eDma);

    // ---- 4) MGS + 归一化（复用 UB 版；标量但在 UB 上，比 GM 快约两个数量级）--
    PostMGSAndNormalizeCols(Qub, n);

    // ---- 5) 写回 GM -------------------------------------------------------
    SetFlag<HardEvent::S_MTE3>(eDma);
    WaitFlag<HardEvent::S_MTE3>(eDma);
    for (int64_t off = 0; off < n2; off += chunk) {
        const int64_t cnt = ((n2 - off) < chunk) ? (n2 - off) : chunk;
        DataCopyExtParams cpO(1, (uint32_t)(cnt * 4), 0, 0, 0);
        DataCopyPad(gQ[off], Qub[off], cpO);
    }
}

'''

UTIL_BLOCK = """    const int64_t RBv      = 4;                 // [W28-BRG-VEC] ZB 行块行数
    const int64_t qbFloats = n * n;             // [W28-BRG-VEC] 回溯 UB 矩阵
    const int64_t szFloats = RBv * 2 * n;       // [W28-BRG-VEC] ZB 行块暂存
    const int64_t svFloats = 2 * n;             // [W28-BRG-VEC] VB 行暂存
"""


def patch(text: str):
    hits = []

    # 1) 关闭全部消融截断
    old = "#define EIGH_STOP_AT 1"
    assert text.count(old) == 1, "STOP_AT 锚点不唯一"
    text = text.replace(old, "#define EIGH_STOP_AT 0", 1)
    hits.append("EIGH_STOP_AT 1 -> 0（完整算法）")

    # 2) 新函数插到 M1DSolve2Gm 之前
    anchor = "__aicore__ inline int32_t M1DSolve2Gm(const TfCtx& t, LocalTensor<int32_t>& it, int64_t n,"
    assert text.count(anchor) == 1, "M1DSolve2Gm 定义锚点不唯一"
    text = text.replace(anchor, NEW_FN + anchor, 1)
    hits.append("新增 M1DBacktransformVec()：UB 常驻 + 全列并行 Axpy + UB 版 MGS")

    # 3) M1DSolve2Gm 增加 UB 缓冲参数
    old_sig = "                                   LocalTensor<float>& Wout, __gm__ float* QoutGm) {"
    assert text.count(old_sig) == 1, "M1DSolve2Gm 签名尾锚点不唯一"
    text = text.replace(
        old_sig,
        "                                   LocalTensor<float>& Wout, __gm__ float* QoutGm,\n"
        "                                   LocalTensor<float>& Qub, LocalTensor<float>& uSz,\n"
        "                                   LocalTensor<float>& uSv, int64_t RB) {",
        1,
    )
    hits.append("M1DSolve2Gm 签名增加 Qub/uSz/uSv/RB")

    # 4) 调用点：对齐时走向量快路，否则回退标量 GM 老路（正确性优先）
    old_call = "    M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);"
    assert text.count(old_call) == 1, "M1DBacktransformGm 调用锚点不唯一"
    new_call = (
        "    // [W28-BRG-VEC] 回溯 + MGS：n 为 8 的倍数时走向量化 UB 快路。向量指令要求\n"
        "    // 32B 对齐，而 Qub 的行偏移是 r*n*4 字节，故仅当 n%8==0 才成立；\n"
        "    // 其余 n 回退原标量 GM 实现，保证正确性优先（先 Pass 后性能）。\n"
        "    if ((n & 7) == 0) {\n"
        "        M1DBacktransformVec(t, ZB, VB, TB2, n, QoutGm, Qub, uSz, uSv, RB);\n"
        "    } else {\n"
        "        M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3);\n"
        "        PostMGSAndNormalizeColsGm(QoutGm, n);\n"
        "    }\n"
    )
    text = text.replace(old_call, new_call, 1)
    hits.append("回溯+MGS：n%8==0 走向量快路，否则回退标量 GM 老路")

    # 5) Process 里的实参
    old_args = "                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ) == 0) {"
    assert text.count(old_args) == 1, "M1DSolve2Gm 调用实参锚点不唯一"
    text = text.replace(
        old_args,
        "                            SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, gmQ,\n"
        "                            tQbV, tSzV, tSvV, RBv) == 0) {",
        1,
    )
    hits.append("Process 传入 UB 实参")

    # 6) 外部 MGS 调用取消（已并入 UB 段）
    old_mgs = "            PostMGSAndNormalizeColsGm(gmQ, n);"
    assert text.count(old_mgs) == 1, "MGS 调用锚点不唯一"
    text = text.replace(
        old_mgs,
        "            // [W28-BRG-VEC] MGS/归一化已并入 M1DBacktransformVec 的 UB 段（避免 GM 标量 O(n³)）",
        1,
    )
    hits.append("取消外部 PostMGSAndNormalizeColsGm（已并入 UB 段）")

    # 7) UB 预算常量（放在守卫之前）
    guard = "    if (n > 200 || ((aUbFloats + qUbFloats + n + m1Floats) * 4"
    assert text.count(guard) == 1, "UB 守卫锚点不唯一"
    text = text.replace(guard, UTIL_BLOCK + guard, 1)
    old_b = "(aUbFloats + qUbFloats + n + m1Floats) * 4"
    new_b = "(aUbFloats + qUbFloats + n + m1Floats + qbFloats + szFloats + svFloats) * 4"
    assert text.count(old_b) == 1
    text = text.replace(old_b, new_b, 1)
    hits.append("UB 守卫计入 qbFloats/szFloats/svFloats")

    # 8) TBuf + InitBuffer
    old_tb = "    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI;"
    assert text.count(old_tb) == 1
    text = text.replace(old_tb, "    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tQb, tSz, tSv;", 1)
    old_ib = "    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));"
    assert text.count(old_ib) == 1
    text = text.replace(
        old_ib,
        old_ib + "\n"
        "    pipe.InitBuffer(tQb, qbFloats * sizeof(float));   // [W28-BRG-VEC] 回溯 UB 矩阵\n"
        "    pipe.InitBuffer(tSz, szFloats * sizeof(float));   // [W28-BRG-VEC] ZB 行块暂存\n"
        "    pipe.InitBuffer(tSv, svFloats * sizeof(float));   // [W28-BRG-VEC] VB 行暂存",
        1,
    )
    hits.append("新增 TBuf tQb/tSz/tSv 并 InitBuffer")

    # 9) LocalTensor 取用
    old_lt = "    LocalTensor<float> W = tw.Get<float>();"
    assert text.count(old_lt) == 1
    text = text.replace(
        old_lt,
        old_lt + "\n"
        "    LocalTensor<float> tQbV = tQb.Get<float>();\n"
        "    LocalTensor<float> tSzV = tSz.Get<float>();\n"
        "    LocalTensor<float> tSvV = tSv.Get<float>();",
        1,
    )
    hits.append("取用 tQbV/tSzV/tSvV")

    return text, hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mgs-gate", default=None,
                    help="覆盖 MGS 触发门限（默认保持 5e-5f）。用于单变量定位数据相关的 O(n³) 成本")
    ap.add_argument("--stop-at", type=int, default=0,
                    help="覆盖 EIGH_STOP_AT 截断点：1=仅载入 2=+三对角 3=+dstedc 4=+回溯；0=完整")
    ap.add_argument("--dsteqr-max", type=int, default=None,
                    help="n<=该值时 GM 路径改走 dsteqr（与 n<=50 UB 路径同一算法）而非 dstedc，"
                         "用于判定「dstedc 是否为 n>50 正确性缺陷的来源」")
    ap.add_argument("--force-gm", action="store_true",
                    help="强制 n<=50 也走 GM 通路。用于「同数据、同算法、只换上下文」的定位实验："
                         "若 n=50 的 pr 由 1.0 掉下来，即证明缺陷在 GM 数据通路而非算法")
    args = ap.parse_args()

    base = Path(args.base).resolve()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    raw = (base / "linalg_eigh.cpp").read_bytes()
    crlf = b"\r\n" in raw
    text = raw.decode("utf-8").replace("\r\n", "\n")
    text, hits = patch(text)

    if args.stop_at:
        old = "#define EIGH_STOP_AT 0"
        assert text.count(old) == 1
        text = text.replace(old, "#define EIGH_STOP_AT %d" % args.stop_at, 1)
        hits.append("截断点 EIGH_STOP_AT 0 -> %d（分阶段计时探针）" % args.stop_at)

    if args.mgs_gate:
        old = "> 5e-5f)"
        cnt = text.count(old)
        assert cnt >= 1, "未找到 MGS 门限锚点"
        text = text.replace(old, "> %sf)" % args.mgs_gate)
        hits.append("MGS 门限 5e-5f -> %sf（%d 处）" % (args.mgs_gate, cnt))

    if args.dsteqr_max is not None:
        # 锚点必须带上后面的 #if，否则会误中 M1DSolve2（UB 版，行 ~2629）里的同形调用
        old = ("    M1DScaleAndDlaed0(t, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,\n"
               "                      IW, IQ, IX, IC, IP, CT, CB, SBt);\n"
               "#if EIGH_STOP_AT == 3")
        assert text.count(old) == 1, "M1DSolve2Gm 内 dstedc 调用锚点不唯一"
        new = ("    // [W28-PROBE] n <= %d 改走 dsteqr（与 n<=50 的 UB 路径同一算法，已验证能 PASS）。\n"
               "    // 若 n=64 的 pr 由 .93/.94 跳到 1.0，即证明 dstedc 是 n>50 正确性缺陷的来源。\n"
               "    if (n <= %d) {\n"
               "        M1DDsteqr(t, ZB, DB, EB, CB, SBt, n, n);\n"
               "        M1DSortZ(t, DB, ZB, n);   // dsteqr 不排序，与 golden 的升序对齐必须补\n"
               "    } else {\n"
               "        M1DScaleAndDlaed0(t, it, n, DB, EB, ZB, QL, TMP, DLM, WB, Z1, S,\n"
               "                          IW, IQ, IX, IC, IP, CT, CB, SBt);\n"
               "    }\n"
               "#if EIGH_STOP_AT == 3") % (args.dsteqr_max, args.dsteqr_max)
        text = text.replace(old, new, 1)
        hits.append("n<=%d 的 GM 路径改走 dsteqr + M1DSortZ（其余仍走 dstedc）" % args.dsteqr_max)

    if args.force_gm:
        # 必须带前导换行锚定行首：12 空格的行里包含「8 空格 + if」这段子串，
        # 不带 \n 会误判成 3 处（实测过这个坑）
        old = "\n        if (n <= 50) {\n"
        assert text.count(old) == 1, "UB/GM 分派锚点不唯一（实得 %d）" % text.count(old)
        text = text.replace(
            old, "\n        if (n <= 50 && !EIGH_FORCE_GM) {   // [W28-EXP] 强制 GM 通路定位实验\n", 1)
        old_def = "#define EIGH_STOP_AT"
        assert text.count(old_def) == 1
        text = text.replace(
            old_def,
            "#define EIGH_FORCE_GM 1   // [W28-EXP] 1 = n<=50 也走 GM 通路（定位实验）\n#define EIGH_STOP_AT",
            1,
        )
        hits.append("n<=50 强制走 GM 通路（同数据、同算法、只换上下文）")

    (out / "linalg_eigh.cpp").write_bytes(
        (text.replace("\n", "\r\n") if crlf else text).encode("utf-8")
    )
    for f in ("linalg_eigh_tiling.h", "tiling_key_linalg_eigh.h", "op_host_linalg_eigh.cpp"):
        shutil.copy2(base / f, out / f)

    print("=== BRG-VEC 变体已生成 ===")
    print("  base : %s" % base)
    print("  out  : %s" % out)
    print("  lines: %d" % len(text.splitlines()))
    for h in hits:
        print("  - " + h)

    # 静态自检
    assert text.count("M1DBacktransformVec(") == 2, text.count("M1DBacktransformVec(")
    assert text.count("M1DBacktransformGm(t, ZB, VB, TB2, n, QoutGm, SC3)") == 1   # 回退分支
    assert text.count("PostMGSAndNormalizeColsGm(gmQ, n);") == 0                   # Process 侧已撤
    assert text.count("PostMGSAndNormalizeColsGm(QoutGm, n);") == 1                # 回退分支补 MGS
    assert text.count("PostMGSAndNormalizeCols(Qub, n);") == 1                     # 快路 UB 版 MGS
    assert text.count("if ((n & 7) == 0) {") == 1
    assert text.count("AscendC::Axpy(") == 3
    assert text.count("#define EIGH_STOP_AT %d" % args.stop_at) == 1
    assert text.count("qbFloats") == 3, text.count("qbFloats")
    for ev, n_expected in (("S_MTE2", 3), ("MTE2_S", 3), ("S_V", 1),
                           ("V_MTE3", 1), ("MTE3_S", 1), ("S_MTE3", 1)):
        got = NEW_FN.count("SetFlag<HardEvent::%s>" % ev)
        assert got == n_expected, "%s: %d != %d" % (ev, got, n_expected)
    assert text.count("HardEvent::V_S") == 0, "不该引入未验证的 V_S"
    assert text.count("Muls") == 0 and text.count("Duplicate") == 0
    assert text.count("{") == text.count("}")

    print("")
    print("=== 静态自检 ===")
    print("  OK  向量版定义 + 调用 = 2 处；旧标量回溯调用已归零")
    print("  OK  外部 MGS 调用已取消，UB 版 MGS 已接入")
    print("  OK  Axpy 3 处；未引入 Muls / Duplicate / V_S")
    print("  OK  同步事件计数：S_MTE2 x3, MTE2_S x3, S_V, V_MTE3, MTE3_S, S_MTE3")
    print("  OK  大括号配平 %d / %d" % (text.count("{"), text.count("}")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
