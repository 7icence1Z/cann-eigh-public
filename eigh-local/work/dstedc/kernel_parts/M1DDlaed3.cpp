// ============================================================================
// M1DDlaed3：蓝本 dlaed3（work/dstedc/dstedc_lapack.py 716–784 行）的 two-float 逐行翻译。
//   功能：世俗更新 + 特征向量合成，就地更新 D(1..k) 与 Q(1..n, 1..k)。
//   段约定（1-based 逻辑索引，沿用蓝本）：
//     D(j)        = tf_get(t, DB + j)          （j=1..n；蓝本 D 形参）
//     Q(i,j)      = tf_get(t, Qb + (i-1)*n + j)（i=1..n 行，j=1..k 列）
//     DLAMBDA(i)  = tf_get(t, DLAMBDAB + i)     （i=1..k）
//     W(i)        = tf_get(t, WB + i)           （i=1..k，函数内就地读写）
//     Q2(flat)    = tf_get(t, Q2B + 蓝本 flat 索引)（蓝本 Q2 为 1-based flat）
//     INDX(i)     = indxT.GetValue(INDXB + i)，CTOT(i) = ctotT.GetValue(CTOTB + i)
//   蓝本 dlaed4(K, J, DLAMBDA, W, RHO, R) ⇒ C++ M1DDlaed4(k, j, t, DLAMBDAB, WB, rho, ...)
//   （D 段 = DLAMBDAB、Z 段 = WB）。
// ============================================================================
__aicore__ inline void M1DDlaed3(int64_t k, int64_t n, int64_t n1, LocalTensor<float>& t,
                                 int64_t DB, int64_t Qb, TwoFloat rho,
                                 int64_t DLAMBDAB, int64_t Q2B,
                                 LocalTensor<int32_t>& indxT, int64_t INDXB,
                                 LocalTensor<int32_t>& ctotT, int64_t CTOTB,
                                 int64_t WB, int64_t SB) {
    // 蓝本 718–719: if K == 0: return
    if (k == 0) {
        return;
    }

    // DELTA 段：紧跟 DLAMBDA 段（占 DLAMBDAB+1..+k）之后。
    //   M1DDlaed4 内部以 unitTmp = DELTAB + n + 4、zzStg = unitTmp + 8（见 linalg_eigh.cpp
    //   844–846 行）分配临时段，DELTAB 之后还需约 16 槽；故 deltab 取 DLAMBDAB + k + 24
    //   为 DELTA(1..k) 及 unitTmp/zzStg 预留余量。调用者需保证 DLAMBDA 段之后有 k+24 槽以上空位。
    const int64_t deltab = DLAMBDAB + k + 24;

    // 蓝本 720: S 段长度 = max((N1+1)*K, N*K) + 8。
    //   ★ UB 化：S 不放栈上（TwoFloat×4096 = 32KB 会爆 AIV 标量栈）⇒ 由调用者提供 SB 段
    //   （需 ≥ max((N1+1)*K, N*K)+8 个 two-float 逻辑槽）。

    // 蓝本 721–725: 对 J=1..K 解世俗方程，回填 D[J] 与 Q(·,J)
    for (int64_t j = 1; j <= k; ++j) {
        TwoFloat dlam = tf_mk(0.0f);                     // 蓝本 722: DLAM, DELTA, INFO = dlaed4(...)
        int64_t info = 0;
        M1DDlaed4(k, j, t, DLAMBDAB, WB, rho, deltab, dlam, info);
        tf_set(t, DB + j, dlam);                         // 蓝本 723: D[J] = DLAM
        for (int64_t i = 1; i <= k; ++i) {               // 蓝本 724: for i in range(1, K + 1)
            tf_set(t, Qb + (i - 1) * n + j, tf_get(t, deltab + i));  // 蓝本 725: Q[i][J] = DELTA[i]
        }
    }

    // 蓝本 726–732: K==1 / K==2 特判
    if (k == 1) {
        // 蓝本 727: pass
    } else if (k == 2) {
        for (int64_t j = 1; j <= k; ++j) {               // 蓝本 729
            const TwoFloat w1 = tf_get(t, Qb + (1 - 1) * n + j);   // 蓝本 730: w1 = Q[1][J]
            const TwoFloat w2 = tf_get(t, Qb + (2 - 1) * n + j);   // 蓝本 730: w2 = Q[2][J]
            tf_set(t, Qb + (1 - 1) * n + j,
                   (indxT.GetValue(INDXB + 1) == 1) ? w1 : w2);    // 蓝本 731: Q[1][J]
            tf_set(t, Qb + (2 - 1) * n + j,
                   (indxT.GetValue(INDXB + 2) == 1) ? w1 : w2);    // 蓝本 732: Q[2][J]
        }
    } else {
        // 蓝本 734–735: S[i] = W[i]
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, SB + i, tf_get(t, WB + i));
        }
        // 蓝本 736–737: W[i] = Q[i][i]
        for (int64_t i = 1; i <= k; ++i) {
            tf_set(t, WB + i, tf_get(t, Qb + (i - 1) * n + i));
        }
        // 蓝本 738–742
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i < j; ++i) {            // 蓝本 739: for I in range(1, J)
                const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));  // 蓝本 740
            }
            for (int64_t i = j + 1; i <= k; ++i) {       // 蓝本 741: for I in range(J + 1, K + 1)
                const TwoFloat dl  = tf_sub(tf_get(t, DLAMBDAB + i), tf_get(t, DLAMBDAB + j));
                const TwoFloat qij = tf_get(t, Qb + (i - 1) * n + j);
                tf_set(t, WB + i, tf_mul(tf_get(t, WB + i), tf_div(qij, dl)));  // 蓝本 742
            }
        }
        // 蓝本 743–744: W[I] = copysign(sqrt(-W[I]), S[I])
        for (int64_t i = 1; i <= k; ++i) {
            const TwoFloat wI = tf_get(t, WB + i);
            tf_set(t, WB + i, tf_copysign(tf_sqrt(tf_neg(wI)), tf_get(t, SB + i)));       // 蓝本 744
        }
        // 蓝本 745–751
        for (int64_t j = 1; j <= k; ++j) {
            for (int64_t i = 1; i <= k; ++i) {
                tf_set(t, SB + i, tf_div(tf_get(t, WB + i), tf_get(t, Qb + (i - 1) * n + j)));  // 蓝本 747
            }
            // 蓝本 748: TEMP = dnrm2(K, S, R)（dnrm2 = sqrt(Σ S[i]²)，见蓝本 42–47 行）
            TwoFloat nsq = tf_mk(0.0f);
            for (int64_t i = 1; i <= k; ++i) {
                nsq = tf_add(nsq, tf_mul(tf_get(t, SB + i), tf_get(t, SB + i)));
            }
            const TwoFloat temp = tf_sqrt(nsq);
            for (int64_t i = 1; i <= k; ++i) {
                const int64_t ii = indxT.GetValue(INDXB + i);                    // 蓝本 750: II = INDX[I]
                tf_set(t, Qb + (i - 1) * n + j, tf_div(tf_get(t, SB + ii), temp));         // 蓝本 751
            }
        }
    }

    // 蓝本 752–755: 110: 更新特征向量
    const int64_t n2  = n - n1;                                          // 蓝本 753
    const int64_t n12 = ctotT.GetValue(CTOTB + 1) + ctotT.GetValue(CTOTB + 2);  // 蓝本 754
    const int64_t n23 = ctotT.GetValue(CTOTB + 2) + ctotT.GetValue(CTOTB + 3);  // 蓝本 755

    // 蓝本 756–758: S[(c-1)*N23 + r] = Q[CTOT[1] + r][c]
    for (int64_t c = 1; c <= k; ++c) {
        for (int64_t r = 1; r <= n23; ++r) {
            tf_set(t, SB + (c - 1) * n23 + r,
                   tf_get(t, Qb + (ctotT.GetValue(CTOTB + 1) + r - 1) * n + c));  // 蓝本 758
        }
    }
    const int64_t iq2 = n1 * n12 + 1;                                   // 蓝本 759
    if (n23 != 0) {                                                    // 蓝本 760
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                TwoFloat acc = tf_mk(0.0f);                             // 蓝本 763
                for (int64_t tt = 1; tt <= n23; ++tt) {                 // 蓝本 764
                    // 蓝本 765: acc += Q2[IQ2 + (t-1)*N2 + (r-1)] * S[(c-1)*N23 + t]
                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + iq2 + (tt - 1) * n2 + (r - 1)),
                                             tf_get(t, SB + (c - 1) * n23 + tt)));
                }
                tf_set(t, Qb + (n1 + r - 1) * n + c, acc);             // 蓝本 766: Q[N1 + r][c] = acc
            }
        }
    } else {                                                          // 蓝本 767
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n2; ++r) {
                tf_set(t, Qb + (n1 + r - 1) * n + c, tf_mk(0.0f));     // 蓝本 770: Q[N1 + r][c] = 0.0
            }
        }
    }

    // 蓝本 771–773: S[(c-1)*N12 + r] = Q[r][c]
    for (int64_t c = 1; c <= k; ++c) {
        for (int64_t r = 1; r <= n12; ++r) {
            tf_set(t, SB + (c - 1) * n12 + r, tf_get(t, Qb + (r - 1) * n + c));  // 蓝本 773
        }
    }
    if (n12 != 0) {                                                   // 蓝本 774
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                TwoFloat acc = tf_mk(0.0f);                             // 蓝本 777
                for (int64_t tt = 1; tt <= n12; ++tt) {                // 蓝本 778
                    // 蓝本 779: acc += Q2[(t-1)*N1 + r] * S[(c-1)*N12 + t]
                    acc = tf_add(acc, tf_mul(tf_get(t, Q2B + (tt - 1) * n1 + r),
                                             tf_get(t, SB + (c - 1) * n12 + tt)));
                }
                tf_set(t, Qb + (r - 1) * n + c, acc);                  // 蓝本 780: Q[r][c] = acc
            }
        }
    } else {                                                          // 蓝本 781
        for (int64_t c = 1; c <= k; ++c) {
            for (int64_t r = 1; r <= n1; ++r) {
                tf_set(t, Qb + (r - 1) * n + c, tf_mk(0.0f));          // 蓝本 784: Q[r][c] = 0.0
            }
        }
    }
}
