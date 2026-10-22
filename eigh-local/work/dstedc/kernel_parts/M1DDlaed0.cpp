// ============================================================================
// M1DDlaed0：LAPACK DLAED0（ICOMPQ=2）三对角分治特征分解，忠实翻译自蓝本
//   work/dstedc/dstedc_lapack.py::dlaed0_2（第 1001–1095 行）。
//   流程：① IWORK/SUBPBS 建分割点 → ② 对角修正 → ③ 叶子（dsteqr + 排序补偿）
//        → ④ 逐级 dlaed1 合并 → ⑤ 按 INDXQ 最终重排。
//
//   段与下标约定（1-based）：
//     D/E：DB+1..n / EB+1..n-1（调用方 M1DTridiag 已产出）
//     Z/Q（dstedc 的 Q 输出）：ZB 段，Z(j,k) = tf_get(t, ZB + (j-1)*n + k)——1..n。
//        ★ dstedc 的 Q 语义是"列 = 特征向量"，与 M1 路径的 Z 一致 ⇒ 直接复用 ZB 段。
//     INDXQ / IWORK / INDX / INDXC / INDXP / COLTYP=CTOT：int32 段（1-based）。
//     ★ SUBPBS 语义：IWORK[SUBPBS] 记录的"剩余分块数" —— 建立阶段用完后复用为
//        索引辅助（随原始蓝本的含义，本实现用"local int64 subpbs"跟踪它，
//        IWORK 段只存切点，与蓝本一致）。
//     ★ 临时段复用：**TMPB** 一个大段（TMPF = n*n + 8 槽）承担
//        叶子排序的 Z2（连续块）+ dlaed1 的 Q2 + dlaed3 的 SB 三个互不重叠的生命周期。
//        此为内存预算的关键简化：n=64 ⇒ TMP ≈ 16384 floats = 64KB（总 UB ≈160KB，仍 <188416B）。
//     DLAMBDAB/WB：各 n+2 槽；dlaed1 的 Z 段 Z1B：n+2 槽；dlaed3 的 Q 段 QLB：n*n（子块连续）。
//
//   ★ 输出：D 升序、Z 列正交；Wout/Qout 由调用方读取（W=λ、Q=特征向量矩阵，行主序）。
// ============================================================================

// 前向声明（dsteqr/M1DSortZ 定义在本文件更后部，因为它们是 kernel 原生函数段）
__aicore__ inline void M1DDsteqr(LocalTensor<float>& t, int64_t ZB, int64_t DB, int64_t EB,
                                 int64_t CB, int64_t SB, int64_t n, int64_t ldZ);

// SMLSIZ（LAPACK 常量）：≤25 走 dsteqr 叶子
constexpr int64_t kSmlsiz = 25;

// dstedc 分治顶层
__aicore__ inline void M1DDlaed0(LocalTensor<float>& t, int64_t n,
                                 int64_t DB, int64_t EB,
                                 int64_t ZB,           // Q 输出（n×n；行=1..n；列=特征向量）
                                 int64_t QLB,          // dlaed1 子块 Q 临时段（连续 matsiz² 槽）
                                 int64_t TMPB,         // 复用大段：叶子 Z2 + dlaed1 Q2 + dlaed3 SB
                                 int64_t DLAMBDAB, int64_t WB,
                                 int64_t Z1B,          // dlaed1 的 Z 段（n+2 槽）
                                 int64_t SBB,          // ★ dlaed3 的 S 段（独立，需 ≥ K*N12 槽）
                                 LocalTensor<int32_t>& iworkT, int64_t IWORKB,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB2,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t CB, int64_t SBt) {
    // ── ① IWORK/SUBPBS（蓝本 1012–1023）──
    iworkT.SetValue(IWORKB + 1, static_cast<int32_t>(n));
    int64_t subpbs = 1;
    while (iworkT.GetValue(IWORKB + subpbs) > kSmlsiz) {
        for (int64_t j = subpbs; j >= 1; --j) {
            iworkT.SetValue(IWORKB + 2 * j, static_cast<int32_t>((iworkT.GetValue(IWORKB + j) + 1) / 2));
            iworkT.SetValue(IWORKB + 2 * j - 1, static_cast<int32_t>(iworkT.GetValue(IWORKB + j) / 2));
        }
        subpbs *= 2;
    }
    for (int64_t j = 2; j <= subpbs; ++j)
        iworkT.SetValue(IWORKB + j, iworkT.GetValue(IWORKB + j) + iworkT.GetValue(IWORKB + j - 1));
    const int64_t spm1 = subpbs - 1;

    // ── ② 对角修正（蓝本 1025–1029）──
    for (int64_t i = 1; i <= spm1; ++i) {
        const int64_t submat = iworkT.GetValue(IWORKB + i) + 1;
        const int64_t smm1 = submat - 1;
        const float ae = tf_abs2(tf_get(t, EB + smm1)).hi;
        tf_set(t, DB + smm1, tf_sub(tf_get(t, DB + smm1), tf_mk(ae)));
        tf_set(t, DB + submat, tf_sub(tf_get(t, DB + submat), tf_mk(ae)));
    }

    // ── ③ 叶子（蓝本 1031–1052）──
    for (int64_t i = 0; i <= spm1; ++i) {
        int64_t submat, matsiz;
        if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 1); }
        else {
            submat = iworkT.GetValue(IWORKB + i) + 1;
            matsiz = iworkT.GetValue(IWORKB + i + 1) - iworkT.GetValue(IWORKB + i);
        }
        // dsteqr 小块：D/E 段直接用偏移（连续向量 ✓）；Zsub 用 TMPB（步长=matsiz，连续段）
        M1DDsteqr(t, TMPB, DB + submat - 1, EB + submat - 1, CB, SBt, matsiz, matsiz);
        // ★ 补偿：dsteqr 输出 λ 未排序 ⇒ 升序 + Z 列同步（步长=matsiz）。顺序表用 indxT(INDEXB2)。
        {
            LocalTensor<int32_t> ord = indxT;
            for (int64_t k2 = 1; k2 <= matsiz; ++k2) ord.SetValue(INDXB2 + k2, (int32_t)k2);
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b < matsiz; ++b) {
                    const float d1 = tf_get(t, DB + submat - 1 + b).hi;
                    const float d2 = tf_get(t, DB + submat - 1 + b + 1).hi;
                    if (d2 < d1) {
                        {   // 交换 D
                            const TwoFloat da = tf_get(t, DB + submat - 1 + b);
                            tf_set(t, DB + submat - 1 + b, tf_get(t, DB + submat - 1 + b + 1));
                            tf_set(t, DB + submat - 1 + b + 1, da);
                        }
                        {   // 交换 ord
                            const int32_t oa2 = ord.GetValue(INDXB2 + b);
                            ord.SetValue(INDXB2 + b, ord.GetValue(INDXB2 + b + 1));
                            ord.SetValue(INDXB2 + b + 1, oa2);
                        }
                    }
                }
            // ★ 写回 Q 子块（2026-10-13 修正）：TMPB 中 dsteqr 的 Z 步长为 matsiz 且**列为 0-based**，
            //   而 ord[] 记录的是 1-based 列号 ⇒ 旧代码 `TMPB + (r-1)*matsiz + src` 既列偏移 1 又原地自覆盖
            //   （先写列 kk 会覆盖稍后仍需读取的源列），实测 Z 非正交 ‖ZᵀZ−I‖≈2718。
            //   改为按 ord 直接从 TMPB 取源列写回 ZB，无需中间缓冲、无自覆盖。
            for (int64_t b = 1; b <= matsiz; ++b) {
                const int32_t src = ord.GetValue(INDXB2 + b);
                for (int64_t a = 1; a <= matsiz; ++a)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(t, TMPB + (a - 1) * matsiz + (src - 1)));
            }
            // INDXQ[SUBMAT..SUBMAT+MATSIZ-1] = 1..MATSIZ（★ 顺序 1..MATSIZ，LAPACK 的隐式假设）
            const int64_t iend = iworkT.GetValue(IWORKB + i + 1);
            for (int64_t j = submat; j <= iend; ++j)
                indxqT.SetValue(INDXQB + j, (int32_t)(j - submat + 1));
        }
    }

    // ── ④ 逐级合并（蓝本 1054–1080）──
    int64_t curlvl = 1;
    while (subpbs > 1) {
        const int64_t spm2 = subpbs - 2;
        int64_t i = 0;
        int64_t curprb = 0;
        while (i <= spm2) {
            int64_t submat, matsiz, msd2;
            if (i == 0) { submat = 1; matsiz = iworkT.GetValue(IWORKB + 2); msd2 = iworkT.GetValue(IWORKB + 1); }
            else {
                submat = iworkT.GetValue(IWORKB + i) + 1;
                matsiz = iworkT.GetValue(IWORKB + i + 2) - iworkT.GetValue(IWORKB + i);
                msd2 = matsiz / 2;
                curprb += 1;
            }
            TwoFloat rho = tf_get(t, EB + submat + msd2 - 1);   // ★ 蓝本 E[SUBMAT+MSD2-1] 保号（旧代码多做 tf_abs2 ⇒ 右子块翻转分支失效；实测 bad 8→5）
            // 子块 D 段 = DB+SUBMAT-1（连续 ✓）；Q 子块拷到 QLB（连续，步长=matsiz）
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b <= matsiz; ++b)
                    tf_set(t, QLB + (a - 1) * matsiz + b,
                           tf_get(t, ZB + (submat + a - 2) * n + (submat + b - 2)));
            M1DDlaed1(matsiz, msd2, t, DB + submat - 1, QLB,
                      indxqT, INDXQB + submat - 1, rho, Z1B, DLAMBDAB, WB, TMPB,
                      indxT, INDXB2, indxcT, INDXCB, indxpT, INDXPB, ctotT, CTOTB,
                      SBB, 0);  // ★修复(2026-10-13)：SB 必须独立段（原 ZB 全段会覆盖子块 Q）
            // 写回子块：D（已在 DB+SUBMAT-1 连续，无需再写）；QLOB；INDXQ
            for (int64_t a = 1; a <= matsiz; ++a)
                for (int64_t b = 1; b <= matsiz; ++b)
                    tf_set(t, ZB + (submat + a - 2) * n + (submat + b - 2),
                           tf_get(t, QLB + (a - 1) * matsiz + b));
            // 蓝本 1078：IWORK[I//2+1] = IWORK[I+2]
            iworkT.SetValue(IWORKB + i / 2 + 1, iworkT.GetValue(IWORKB + i + 2));
            i += 2;
        }
        subpbs /= 2;
        curlvl += 1;
    }

    // ── ⑤ 最终重排（蓝本 1082–1093）──
    // 按最终 INDXQ 把 D/Z 重排成升序输出（由 dlaed1 的 dlamrg 保证 INDXQ 是 1-based 排列）
    {
        // Dnew/Znew 复用 TMPB（重排过程中先做 D，再做 Z 列；TMPB 足够大）
        for (int64_t k2 = 1; k2 <= n; ++k2) {
            const int64_t j = indxqT.GetValue(INDXQB + k2);
            tf_set(t, TMPB + k2, tf_get(t, DB + j));
        }
        for (int64_t k2 = 1; k2 <= n; ++k2)
            tf_set(t, DB + k2, tf_get(t, TMPB + k2));
        for (int64_t col = 1; col <= n; ++col) {
            const int64_t j = indxqT.GetValue(INDXQB + col);
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, TMPB + (col - 1) * n + (r - 1), tf_get(t, ZB + (r - 1) * n + (j - 1)));
        }
        for (int64_t col = 1; col <= n; ++col)
            for (int64_t r = 1; r <= n; ++r)
                tf_set(t, ZB + (r - 1) * n + (col - 1), tf_get(t, TMPB + (col - 1) * n + (r - 1)));
        // 重排后 INDXQ 即恒等
        for (int64_t k2 = 1; k2 <= n; ++k2) indxqT.SetValue(INDXQB + k2, (int32_t)k2);
    }
}
