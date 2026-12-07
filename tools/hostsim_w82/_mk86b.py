# -*- coding: utf-8 -*-
"""w86 第二轮：把 n>200 / n<=200 的分支提到内层循环外（去掉每次迭代的分支开销）。"""
import io, sys

P = r"D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256\linalg_eigh.cpp"
s = io.open(P, encoding="utf-8").read()

# ---------- matvec ----------
old = """        for (int64_t i = sub; i < act; i += nSub) {
            // [w86] n>200 用 f32 乘积 + Kahan 补偿累加；n≤200 用 w77 的两-float 累加（逐位一致）
            const bool kahan = (n > 200);
            float sAcc = 0.0f, cAcc = 0.0f;
            TwoFloat acc = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j) {
                // [w76] A 恒对称(逐位)：j>i 时读镜像元 A[j][i]，于是块内只需维护下三角
                const int64_t ia = (j <= i) ? i : j;
                const int64_t ja = (j <= i) ? j : i;
                const TwoFloat av = tf_get(t, AB + (beg + ia) * n + (beg + ja));
                const TwoFloat vv = M1PV2(j);
                if (kahan) {
                    const float prod = av.hi * vv.hi;
                    const float yv   = prod - cAcc;
                    const float tv   = sAcc + yv;
                    cAcc = (tv - sAcc) - yv;
                    sAcc = tv;
                } else {
                    acc = tf_add(acc, tf_mul(av, vv));
                }
            }
            if (kahan) M1PU2_SET(i, tf_mul(tf_add(tf_mk(sAcc), tf_mk(cAcc)), bta));
            else       M1PU2_SET(i, tf_mul(acc, bta));
        }"""
new = """        for (int64_t i = sub; i < act; i += nSub) {
            // [w86] 分支提到内层循环外：n>200 走 w80 的 f32+Kahan，n≤200 走 w77 的两-float
            if (n > 200) {
                float sAcc = 0.0f, cAcc = 0.0f;
                for (int64_t j = 0; j < act; ++j) {
                    const int64_t ia = (j <= i) ? i : j;
                    const int64_t ja = (j <= i) ? j : i;
                    const TwoFloat av = tf_get(t, AB + (beg + ia) * n + (beg + ja));
                    const TwoFloat vv = M1PV2(j);
                    const float prod = av.hi * vv.hi;
                    const float yv   = prod - cAcc;
                    const float tv   = sAcc + yv;
                    cAcc = (tv - sAcc) - yv;
                    sAcc = tv;
                }
                M1PU2_SET(i, tf_mul(tf_add(tf_mk(sAcc), tf_mk(cAcc)), bta));
            } else {
                TwoFloat acc = tf_mk(0.0f);
                for (int64_t j = 0; j < act; ++j) {
                    // [w76] A 恒对称(逐位)：j>i 时读镜像元 A[j][i]，于是块内只需维护下三角
                    const int64_t ia = (j <= i) ? i : j;
                    const int64_t ja = (j <= i) ? j : i;
                    acc = tf_add(acc, tf_mul(tf_get(t, AB + (beg + ia) * n + (beg + ja)), M1PV2(j)));
                }
                M1PU2_SET(i, tf_mul(acc, bta));
            }
        }"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)

# ---------- rank-2 ----------
old = """        for (int64_t i = sub; i < act; i += nSub) {
            const TwoFloat ui = M1PU2(i);
            const TwoFloat vi = M1PV2(i);
            for (int64_t j = 0; j <= i; ++j) {                        // [w76] 只更新下三角
                const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                const TwoFloat vj  = M1PV2(j);
                const TwoFloat uj  = M1PU2(j);
                // [w86] n>200 用 f32 增量（w80 提速）；n≤200 用 w77 的两-float 增量（逐位一致）
                if (n > 200) {
                    const float dh = ui.hi * vj.hi + vi.hi * uj.hi;
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_mk(dh)));
                } else {
                    const TwoFloat d = tf_add(tf_mul(ui, vj), tf_mul(vi, uj));
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, d));
                }
            }
        }"""
new = """        if (n > 200) {
            for (int64_t i = sub; i < act; i += nSub) {
                const TwoFloat ui = M1PU2(i);
                const TwoFloat vi = M1PV2(i);
                for (int64_t j = 0; j <= i; ++j) {                    // [w76] 只更新下三角
                    const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                    const TwoFloat vj  = M1PV2(j);
                    const TwoFloat uj  = M1PU2(j);
                    const float dh = ui.hi * vj.hi + vi.hi * uj.hi;
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_mk(dh)));
                }
            }
        } else {
            for (int64_t i = sub; i < act; i += nSub) {
                const TwoFloat ui = M1PU2(i);
                const TwoFloat vi = M1PV2(i);
                for (int64_t j = 0; j <= i; ++j) {                    // [w76] 只更新下三角
                    const TwoFloat cur = tf_get(t, AB + (beg + i) * n + (beg + j));
                    const TwoFloat vj  = M1PV2(j);
                    const TwoFloat uj  = M1PU2(j);
                    const TwoFloat d   = tf_add(tf_mul(ui, vj), tf_mul(vi, uj));
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, d));
                }
            }
        }"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)

io.open(P, "w", encoding="utf-8", newline="\r\n").write(s)
print("ok, hoisted both branches")
