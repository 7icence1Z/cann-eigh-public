#!/usr/bin/env python3
"""round-9 patch applier — 把 R9 的 GM 大 n 改动确定性地施加到 submit/code。

可重复执行（幂等）：已应用则跳过。用法：
    python3 work/nightly/tools/apply_r9.py            # 应用
    python3 work/nightly/tools/apply_r9.py --check    # 只检查是否已应用
"""
import sys

KERNEL = "/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp"
HOST = "/home/wzh/go/cannjudge/eigh/submit/code/op_host/linalg_eigh.cpp"

# (旧片段, 新片段) —— 逐条定位，唯一匹配才替换
KERNEL_PATCHES = [
    # 1) 规模分档守卫（n<=50 UB 原判据；n>50 GM 预算判据；n>256 一律 return）
    (
        """    const int64_t m1Floats = (n <= 25) ? (6 * n * n + 10 * n + 16)
                                      : (n <= 50) ? (12 * n * n + 24 * n + 208)
                                                  : 8;
    if ((2 * n * n * 4 + n * 4 + m1Floats * 4) > (int64_t)EIGH_UB_USABLE) {
        return;
    }
    (void)stride;""",
        """    const int64_t m1Floats = (n <= 25) ? (6 * n * n + 10 * n + 16)
                                      : (n <= 50) ? (12 * n * n + 24 * n + 208)
                                                  : 8;
    // [R9-20261015] 规模分档：
    //   n<=50      => UB 后端，按原 UB 容量公式守护（逐位不变）；
    //   50<n<=128  => GM 后端（TfCtx 段驻 workspace），A/Q 仍驻 UB；
    //   128<n<=256 => GM 后端 + A/Q 亦驻 workspace（UB 占用降为 O(n)）；
    //   n>256 或总 workspace 超预算 => 直接 return（先判后分配，不得先分配再 return）。
    const bool r9Large = (n > 128 && n <= 256);
    if (n <= 50) {
        if ((2 * n * n * 4 + n * 4 + m1Floats * 4) > (int64_t)EIGH_UB_USABLE) {
            return;
        }
    } else {
        // 每核切片与 host 侧同一公式 EighGmSliceBytes（host/kernel 唯一口径）。
        const int64_t sliceBytes = EighGmSliceBytes(n, r9Large);
        const int64_t totalBytes = (int64_t)batch * sliceBytes;
        if (n > 256 || totalBytes > (int64_t)EIGH_GM_BUDGET) {
            return;
        }
    }
    (void)stride;""",
    ),
    # 2) ws 步长改用对齐后的切片（与 host 申请量一致）
    (
        """    const int64_t wsSlots = (n > 50) ? (6 * n * n + 12 * n + 128) : 0;
    __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
                             + static_cast<int64_t>(blkIdx) * wsSlots * 2;""",
        """    // [R9-20261015] 每核私有切片步长 = host 侧同一公式 EighGmSliceBytes（已 512B 对齐），
    //   保证 host 申请的 workspaceSize 与 kernel 的切片索引完全一致。
    const int64_t wsSliceFloats = (n > 50)
        ? (EighGmSliceBytes(n, r9Large) / static_cast<int64_t>(sizeof(float))) : 0;
    const int64_t wsSlots = (n > 50) ? (6 * n * n + 12 * n + 128) : 0;
    __gm__ float* const ws = reinterpret_cast<__gm__ float*>(workspace_)
                             + static_cast<int64_t>(blkIdx) * wsSliceFloats;""",
    ),
    # 3) A/Q 在大 n 下不驻 UB + 统一访问器
    (
        """    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI;
    pipe.InitBuffer(tA, n * n * sizeof(float));
    pipe.InitBuffer(tQ, n * n * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));""",
        """    TPipe pipe;
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI;
    // [R9-20261015] n>128：A/Q 的 2n² 无法驻 UB（n=200 => 320000B > 196608B），
    //   故 A、Q 改驻 workspace 私有切片；n<=128 仍走 UB => 逐位不变。
    //   UB 侧保留 1 个 float 的占位 buffer，使 LocalTensor 句柄始终有效
    //   （大 n 分支不会访问它），避免 InitBuffer(0) 的边界行为。
    const int64_t aqFloats = r9Large ? 1 : (n * n);
    pipe.InitBuffer(tA, aqFloats * sizeof(float));
    pipe.InitBuffer(tQ, aqFloats * sizeof(float));
    pipe.InitBuffer(tw, n * sizeof(float));""",
    ),
    # 4) tI 上界随 dstedc 覆盖范围放大到 256
    (
        """    const int64_t iFloats = (n <= 128) ? (6 * (n + 8)) : 8;
    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));""",
        """    // [R9-20261015] 上界由 128 扩至 256：dstedc 分支现覆盖 n<=256，tI 必须同步放大
    //   （n=256 => 6*264 = 1584 槽 = 6336B，仍远小于 UB 余量）。
    const int64_t iFloats = (n <= 256) ? (6 * (n + 8)) : 8;
    pipe.InitBuffer(tI, iFloats * sizeof(int32_t));""",
    ),
    # 5) 访问器定义（插在 W 之后）
    (
        """    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();

    const event_t evt0 = EVENT_ID0;""",
        """    LocalTensor<float> A = tA.Get<float>();
    LocalTensor<float> Q = tQ.Get<float>();
    LocalTensor<float> W = tw.Get<float>();

    // [R9-20261015] 大 n：A、Q 的 GM 私有切片（位于 TfCtx 段之后）。
    //   切片布局（float）：[0, wsSlots*2) = TfCtx 段；随后 A[n²]、Q[n²]。
    __gm__ float* const gmAQ = ws + wsSlots * 2;
    __gm__ float* const gmQ  = gmAQ + (r9Large ? (n * n) : 0);
    // 统一访问器：n<=128 走 UB（与旧代码逐位等价），n>128 走 GM。
    auto AGet = [&](int64_t i) -> float { return r9Large ? gmAQ[i] : A.GetValue(i); };
    auto ASet = [&](int64_t i, float v) -> void { if (r9Large) gmAQ[i] = v; else A.SetValue(i, v); };
    auto QGet = [&](int64_t i) -> float { return r9Large ? gmQ[i] : Q.GetValue(i); };
    auto QSet = [&](int64_t i, float v) -> void { if (r9Large) gmQ[i] = v; else Q.SetValue(i, v); };

    const event_t evt0 = EVENT_ID0;""",
    ),
    # 6) A 搬入 + UPLO 补全 + Q=I
    (
        """        // [v2] 1) DataCopyPad 搬入 A 原样（GM->UB，字节级非对齐安全）
        {
            DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpIn, pad);
            SetFlag<HardEvent::MTE2_S>(evt0);
            WaitFlag<HardEvent::MTE2_S>(evt0);
        }

        // [v2] 2) 就地组装 A_eff（UPLO 三角补全；读另一侧、写选中侧之外，就地安全）
        if (uplo == 0) {          // 'L'：上三角用下三角覆盖  A_eff[i][j] = A[j][i] (i<j)
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i + 1; j < n; ++j)
                    A.SetValue(i * n + j, A.GetValue(j * n + i));
        } else {                  // 'U'：下三角用上三角覆盖
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < i; ++j)
                    A.SetValue(i * n + j, A.GetValue(j * n + i));
        }

        // [v2] 3) Q = I
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                Q.SetValue(i * n + j, (i == j) ? 1.0f : 0.0f);""",
        """        // [v2] 1) DataCopyPad 搬入 A 原样（GM->UB，字节级非对齐安全）
        if (r9Large) {
            // [R9-20261015] 大 n：A 直接驻 GM 私有切片，无需 GM->UB 搬运。
            for (int64_t i = 0; i < n * n; ++i) gmAQ[i] = gA.GetValue(i);
        } else {
            DataCopyExtParams cpIn(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
            DataCopyPad(A, gA, cpIn, pad);
        }
        SetFlag<HardEvent::MTE2_S>(evt0);
        WaitFlag<HardEvent::MTE2_S>(evt0);

        // [v2] 2) 就地组装 A_eff（UPLO 三角补全；读另一侧、写选中侧之外，就地安全）
        if (uplo == 0) {          // 'L'：上三角用下三角覆盖  A_eff[i][j] = A[j][i] (i<j)
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = i + 1; j < n; ++j)
                    ASet(i * n + j, AGet(j * n + i));
        } else {                  // 'U'：下三角用上三角覆盖
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < i; ++j)
                    ASet(i * n + j, AGet(j * n + i));
        }

        // [v2] 3) Q = I
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < n; ++j)
                QSet(i * n + j, (i == j) ? 1.0f : 0.0f);""",
    ),
    # 7) 分支上界 128 -> 256
    (
        """        } else if (n <= 128) {
            // [A2-20261014] n>50：段整体驻 GM workspace（每核私有），dstedc 分治链在 GM 上跑。""",
        """        } else if (n <= 256) {
            // [R9-20261015] 上界由 128 扩至 256（A/Q 在大 n 下亦驻 GM，见 gmAQ/gmQ）。
            // [A2-20261014] n>50：段整体驻 GM workspace（每核私有），dstedc 分治链在 GM 上跑。""",
    ),
    # 8) GM 分支：A 从访问器读、Q 经 QoutGm 写
    (
        """                    tf_set(tGm, AB + i * n + j, tf_mk(A.GetValue(i * n + j)));""",
        """                    tf_set(tGm, AB + i * n + j, tf_mk(AGet(i * n + j)));""",
    ),
    (
        """            M1DSolve2(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                      SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, Q);""",
        """            M1DSolve2(tGm, it, n, AB, ZB, VB, DB, EB, TB2, CB, SBt, QL, TMP, DLM, WB, Z1, S,
                      SC1, SC2, SC3, IW, IQ, IX, IC, IP, CT, W, Q, r9Large ? gmQ : nullptr);""",
    ),
    # 9) V 写回：大 n 从 GM 切片搬回
    (
        """            DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
            DataCopyPad(gV, Q, cpV);""",
        """            if (r9Large) {
                // [R9-20261015] 大 n：Q 已在 GM 私有切片，逐元素搬回 V。
                for (int64_t i = 0; i < n * n; ++i) gV.SetValue(i, gmQ[i]);
            } else {
                DataCopyExtParams cpV(1, (uint32_t)(n * n * 4), 0, 0, 0);
                DataCopyPad(gV, Q, cpV);
            }""",
    ),
    # 10) M1DSolve2 增加 QoutGm 形参
    (
        """                                 LocalTensor<float>& Wout, LocalTensor<float>& Qout) {
    M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);""",
        """                                 LocalTensor<float>& Wout, LocalTensor<float>& Qout,
                                 __gm__ float* QoutGm = nullptr) {
    M1DTridiag(t, AB, DB, EB, TB2, VB, n, SC1, SC2);""",
    ),
    (
        """    M1DBacktransform(t, ZB, VB, TB2, n, Qout, SC3);
}""",
        """    M1DBacktransform(t, ZB, VB, TB2, n, Qout, SC3, QoutGm);
}""",
    ),
    # 11) M1DBacktransform 支持 GM 输出
    (
        """__aicore__ inline void M1DBacktransform(const TfCtx& t, int64_t ZB, int64_t VB,
                                        int64_t TB, int64_t n, LocalTensor<float>& Qout,
                                        int64_t SC3 = -1) {""",
        """__aicore__ inline void M1DBacktransform(const TfCtx& t, int64_t ZB, int64_t VB,
                                        int64_t TB, int64_t n, LocalTensor<float>& Qout,
                                        int64_t SC3 = -1, __gm__ float* QoutGm = nullptr) {""",
    ),
    (
        """        for (int64_t r = 0; r < n; ++r) Qout.SetValue(r * n + col, M1O(r).hi);""",
        """        for (int64_t r = 0; r < n; ++r) {
            const float qv = M1O(r).hi;
            if (QoutGm != nullptr) QoutGm[r * n + col] = qv;
            else                   Qout.SetValue(r * n + col, qv);
        }""",
    ),
]

HOST_OLD = """        {
            const size_t nn = static_cast<size_t>(tiling->n) * tiling->n;
            const size_t perCore = 2 * (6 * nn + 12 * static_cast<size_t>(tiling->n) + 128)
                                   * sizeof(float);
            const bool needGmWs = (tiling->n > 50 && tiling->n <= 128);
            currentWorkspace[0] = needGmWs
                                  ? (static_cast<size_t>(num_cores_aiv) * perCore) : 0;
        }"""

HOST_NEW = """        {
            // [R9-20261015] 规模分档（与 kernel Process 的守卫逐条对应）：
            //   n<=50      => UB 后端，无需 workspace；
            //   50<n<=128  => GM 后端，A/Q 仍驻 UB；
            //   128<n<=256 => GM 后端 + A/Q 亦驻 GM，切片按 EighGmSliceBytes(large=true)；
            //   n>256 或总量超 EIGH_GM_BUDGET => 申请 0，让 kernel 侧一致 return。
            const int64_t n64 = static_cast<int64_t>(tiling->n);
            if (n64 > 128 && n64 <= 256) {
                const int64_t slice = EighGmSliceBytes(n64, /*large=*/true);
                const int64_t total = static_cast<int64_t>(tiling->batch) * slice;
                size_t want = 0;
                if (total > 0 && total <= EIGH_GM_BUDGET) {
                    want = static_cast<size_t>(num_cores_aiv) * static_cast<size_t>(slice);
                    // 核数多于 batch 时只需 batch 片私有切片，避免无谓扩张。
                    if (want > static_cast<size_t>(total)) want = static_cast<size_t>(total);
                }
                currentWorkspace[0] = want;
            } else {
                // n<=128：原公式，但按 512B 对齐 —— 必须与 kernel 的 wsSliceFloats 完全一致
                // （EighGmSliceBytes），否则核 k 的切片起点会越过已分配区。
                const size_t nn = static_cast<size_t>(tiling->n) * tiling->n;
                const size_t perCore = 2 * (6 * nn + 12 * static_cast<size_t>(tiling->n) + 128)
                                       * sizeof(float);
                const size_t perCoreAligned = (perCore + 511u) & ~static_cast<size_t>(511u);
                const bool needGmWs = (tiling->n > 50 && tiling->n <= 128);
                currentWorkspace[0] = needGmWs
                                      ? (static_cast<size_t>(num_cores_aiv) * perCoreAligned) : 0;
            }
        }"""


def apply(path, patches, check_only=False):
    src = open(path).read()
    applied, pending = 0, []
    for old, new in patches:
        if new in src and old not in src:
            applied += 1
        elif old in src:
            if src.count(old) != 1:
                pending.append(("AMBIGUOUS(%d)" % src.count(old), old[:60]))
                continue
            if not check_only:
                src = src.replace(old, new, 1)
            applied += 1
        else:
            pending.append(("MISSING", old[:60]))
    if not check_only and pending == []:
        open(path, "w").write(src)
    return applied, pending, len(patches)


def main():
    check = "--check" in sys.argv
    total_pending = []
    for path, patches in ((KERNEL, KERNEL_PATCHES), (HOST, [(HOST_OLD, HOST_NEW)])):
        a, p, n = apply(path, patches, check_only=check)
        print(f"{path.split('/')[-1]}: {a}/{n} applied" + ("" if not p else f"  PENDING={p}"))
        total_pending += p
    if total_pending:
        print("NOT FULLY APPLIED")
        return 1
    print("ALL PATCHES APPLIED" + (" (check mode)" if check else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
