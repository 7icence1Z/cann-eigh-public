// ============================================================================
// M1DDlaed1：LAPACK DLAED1（合并两个已排序子块，就地修改 D/Q/INDXQ）
//   忠实翻译自蓝本 work/dstedc/dstedc_lapack.py::dlaed1（第 974–993 行）。
//   链：dlaed2（排序+deflation）→ 若 K≠0 则 dlaed3（secular 更新）+ dlamrg（重排）
//                      → 若 K==0 则 INDXQ(i)=i
//
//   下标/段约定（1-based）：
//     D(j)   = tf_get(t, DB + j)              j=1..n
//     Q(i,j) = tf_get(t, Qb + (i-1)*n + j)    i=1..n, j=1..n（子块共享步长 n）
//     Z(j)   = tf_get(t, ZB + j)              j=1..n（dlaed1 构造，供 dlaed2 使用）
//     INDXQ(i) 通过 indxqT(INDXQB + i) 读写（int32，1-based）
//   返回：D/Q/INDXQ 就地更新；rho 通过引用更新。
//
//   ★ Dlamrg 调用约定：其 aBase 是**物理 float 索引**、indexBase 从 +0 开始写出。
//     蓝本 dlamrg 的 A 是 two-float 逻辑数组、index 是 1-based 列表 ⇒
//     aBase = DB*2（two-float 每逻辑元素占 2 个物理 float）、indexBase = INDXQB + 1。
// ============================================================================
__aicore__ inline void M1DDlaed1(int64_t n, int64_t cutpnt, LocalTensor<float>& t,
                                 int64_t DB, int64_t Qb,
                                 LocalTensor<int32_t>& indxqT, int64_t INDXQB,
                                 TwoFloat& rho, int64_t ZB,
                                 int64_t DLAMBDAB, int64_t WB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& indxcT, int64_t INDXCB,
                                 LocalTensor<int32_t>& indxpT, int64_t INDXPB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t SB, int64_t EPS_SCALE_I32) {
    // 蓝本 976–983: Z(1..CUTPNT) = Q(CUTPNT, 1..CUTPNT)；Z(CUTPNT+1..N) = Q(CUTPNT+1, ...)
    for (int64_t i = 1; i <= cutpnt; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (cutpnt - 1) * n + i));
    const int64_t zpp1 = cutpnt + 1;
    for (int64_t i = zpp1; i <= n; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (zpp1 - 1) * n + i));

    // 蓝本 984: 合并 + deflation
    int64_t k = 0;
    M1DDlaed2(n, cutpnt, t, DB, Qb, indxqT, INDXQB, rho, ZB, EPS_SCALE_I32,
              DLAMBDAB, WB, Q2B, indxT, INDXB, indxcT, INDXCB, indxpT, INDXPB,
              ctotT, CTOTB, k);

    if (k != 0) {
        // 蓝本 986–988: dlaed3(K, N, CUTPNT, D, Q, RHO, DLAMBDA, Q2, INDXC, COLTYP, W)
        M1DDlaed3(k, n, cutpnt, t, DB, Qb, rho, DLAMBDAB, Q2B,
                  indxcT, INDXCB, ctotT, CTOTB, WB, SB);
        const int64_t n1 = k, n2 = n - k;
        // 蓝本 988: INDXQ = dlamrg(N1, N2, D, 1, -1)
        Dlamrg(n1, n2, t, (DB + 1) * 2, 2, 1, -1, indxqT, INDXQB + 1);  // ★修复：同 dlaed2 的 off-by-one
    } else {
        // 蓝本 990–992: INDXQ(i) = i
        for (int64_t i = 1; i <= n; ++i)
            indxqT.SetValue(INDXQB + i, static_cast<int32_t>(i));
    }
}
