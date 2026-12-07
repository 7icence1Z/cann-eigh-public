# -*- coding: utf-8 -*-
"""w86-g256：把 w80-fast 的三类提速全部门控到 n > 200。
n ≤ 200 走 w77-safe-v2 的原始两-float 路径（逐位一致），n=256 走 w80 快速路径。"""
import io, sys

P = r"D:\cann2026\cann-eigh-w27\eigh\variants\w86-g256\linalg_eigh.cpp"
s = io.open(P, encoding="utf-8").read()
n_edit = 0


def rep(old, new, cnt=1, tag=""):
    global s, n_edit
    c = s.count(old)
    if c != cnt:
        sys.exit("ABORT %s: expected %d occurrences, got %d\n%r" % (tag, cnt, c, old[:120]))
    s = s.replace(old, new)
    n_edit += cnt
    print("ok  %-10s x%d" % (tag, cnt))


# ---- ① 合并 GEMM 向量化：n≤200 恢复 w77 的 (n == rootN) 门 ----
old = "        if (gtile != nullptr && gacc != nullptr && k > 0 && n >= 8) {"
new = ("        // [w86] n≤200 用 w77 的门 (n == rootN)，n>200 才放开到 n>=8（逐位一致的关键）\n"
       "        if (gtile != nullptr && gacc != nullptr && k > 0 && ((n > 200) ? (n >= 8) : (n == rootN))) {")
rep(old, new, 2, "gemm-gate")

# ---- ② u/v UB 缓存：n≤200 关闭 ----
old = ("    const bool cacheUV = (!smallN) && (vC != nullptr) && (uC != nullptr) && (nSub == 1);  // [w79]")
new = ("    // [w86] u/v UB 缓存只在 n>200 开启；n≤200 走 w77 的逐元素 GM 读（逐位一致）\n"
       "    const bool cacheUV = (!smallN) && (vC != nullptr) && (uC != nullptr) && (nSub == 1) && (n > 200);")
rep(old, new, 1, "cacheUV")

# ---- ③ matvec：n>200 用 f32 乘积 + Kahan，否则 w77 的两-float 累加 ----
old = """            // [w80] f32 乘积 + Kahan 补偿累加：每元素 ~5 个 f32 操作（原两-float 约 16 个）
            float sAcc = 0.0f, cAcc = 0.0f;
            for (int64_t j = 0; j < act; ++j) {"""
new = """            // [w86] n>200 用 f32 乘积 + Kahan 补偿累加；n≤200 用 w77 的两-float 累加（逐位一致）
            const bool kahan = (n > 200);
            float sAcc = 0.0f, cAcc = 0.0f;
            TwoFloat acc = tf_mk(0.0f);
            for (int64_t j = 0; j < act; ++j) {"""
rep(old, new, 1, "matvec-head")

old = """                const TwoFloat av = tf_get(t, AB + (beg + ia) * n + (beg + ja));
                const TwoFloat vv = M1PV2(j);
                const float prod  = av.hi * vv.hi;
                const float yv    = prod - cAcc;
                const float tv    = sAcc + yv;
                cAcc = (tv - sAcc) - yv;
                sAcc = tv;
            }
            M1PU2_SET(i, tf_mul(tf_add(tf_mk(sAcc), tf_mk(cAcc)), bta));"""
new = """                const TwoFloat av = tf_get(t, AB + (beg + ia) * n + (beg + ja));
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
            else       M1PU2_SET(i, tf_mul(acc, bta));"""
rep(old, new, 1, "matvec-body")

# ---- ④ rank-2 更新：n>200 用 f32 增量，否则两-float ----
old = """                // [w80] 增量只用 f32 hi 平面算（误差 ~eps·|d|），再以两-float 减法扣除
                const float dh = ui.hi * vj.hi + vi.hi * uj.hi;
                tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_mk(dh)));"""
new = """                // [w86] n>200 用 f32 增量（w80 提速）；n≤200 用 w77 的两-float 增量（逐位一致）
                if (n > 200) {
                    const float dh = ui.hi * vj.hi + vi.hi * uj.hi;
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, tf_mk(dh)));
                } else {
                    const TwoFloat d = tf_add(tf_mul(ui, vj), tf_mul(vi, uj));
                    tf_set(t, AB + (beg + i) * n + (beg + j), tf_sub(cur, d));
                }"""
rep(old, new, 1, "rank2")

# ---- ⑤ UB 预算：n≤200 不计 u/v 缓存（与 w77 完全相同的表达式）----
old = "    if (n > 256 || ((aUbFloats + qUbFloats + n + m1Floats + qbFloats + szFloats + svFloats + 4 * n) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {"
new = ("    // [w86] n≤200 的 UB 预算表达式与 w77 逐字相同（不计 u/v 缓存 4n 个 float）\n"
       "    const int64_t uvFloats = (n > 200) ? (4 * n) : 0;\n"
       "    if (n > 256 || ((aUbFloats + qUbFloats + n + m1Floats + qbFloats + szFloats + svFloats + uvFloats) * 4 + iFloats * 4) > (int64_t)EIGH_UB_USABLE) {")
rep(old, new, 1, "budget")

# ---- ⑥ u/v 缓存 Buffer：n≤200 只占 8 个 float（不白占 UB，也不留未 InitBuffer 的 TBuf）----
old = """    TBuf<TPosition::VECCALC> tCv, tCu;              // [w79] u/v UB 缓存
    pipe.InitBuffer(tCv, 2 * n * sizeof(float));
    pipe.InitBuffer(tCu, 2 * n * sizeof(float));"""
new = """    TBuf<TPosition::VECCALC> tCv, tCu;              // [w79] u/v UB 缓存
    // [w86] 只有 n>200 才真分配 2n 个 float；n≤200 给 8 个占位，保证 TBuf 已初始化且不白占 UB
    const int64_t uvCap = (n > 200) ? (2 * n) : 8;
    pipe.InitBuffer(tCv, uvCap * sizeof(float));
    pipe.InitBuffer(tCu, uvCap * sizeof(float));"""
rep(old, new, 1, "initbuffer")

io.open(P, "w", encoding="utf-8", newline="\r\n").write(s)
print("edits:", n_edit, "-> written")
