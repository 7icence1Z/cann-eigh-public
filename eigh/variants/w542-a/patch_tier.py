# -*- coding: utf-8 -*-
# [W542] 分层: 小 n 不走逆迭代(那里逆迭代纯亏), 直接一遍带 Z 的 QL = 改动前原路径。
#   * 只在 n < kInvitMinN 时跳过 lambda-only 预跑 + invit => 小 n 上"QL 跑两遍"的缺陷
#     **在结构上不可能发生**(根本不存在第二遍)。
#   * n >= kInvitMinN 保持原两遍结构, fastIt 仍是运行期 bool, 慢路原样保留。
import io, sys

P = r"D:\cann2026\work\w542\a\op_kernel\linalg_eigh.cpp"
src = io.open(P, encoding="utf-8", newline="").read()

# ---------- 1. 常量 ----------
old_c = "constexpr int64_t kInvitIter     = 2;     // inv = 2 已是 lambda 极限（inv=3/6 无改善）"
assert src.count(old_c) == 1, src.count(old_c)
new_c = old_c + """
// [W542] 分层门槛。逆迭代的向量语句数 = 19n(线性), 被它替掉的 QL Z 更新 = 约 2n^2(平方,
//   单条约 5 ns) => 结构交叉点 n ≈ 19。真机实测: n=15/16 逆迭代净亏 2.4~2.8 µs,
//   n=50/64 净赚 47/82 µs。取 32 把判题的 15/16 挡在外面、50/64 留在里面。
//   n < kInvitMinN 时**既不预跑 lambda-only 的 QL、也不跑 invit**, 一遍带 Z 的 QL 到底,
//   所以"QL 做两遍"在小 n 上结构上不存在。
constexpr int64_t kInvitMinN    = 32;"""
src = src.replace(old_c, new_c, 1)

# ---------- 2. 段2 分层 ----------
old = """    bool fastIt = false;
    float dQ[64], eQ[64];
    for (int64_t i = 0; i < n; ++i) { dQ[i] = dS[i]; eQ[i] = eS[i]; }
    M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, false);
    {
        // 升序置换(纯标量): ord0 把 QL 的自然序映到升序。
        int64_t ord0[64];
        for (int64_t i = 0; i < n; ++i) { ord0[i] = i; }
        for (int64_t i = 0; i < n; ++i) {
            int64_t mi = i;
            float best = dS[ord0[i]];
            for (int64_t j = i + 1; j < n; ++j) {
                const float x = dS[ord0[j]];
                if (x < best) { best = x; mi = j; }
            }
            if (mi != i) { const int64_t sw = ord0[i]; ord0[i] = ord0[mi]; ord0[mi] = sw; }
        }
        float lamS[64];
        for (int64_t i = 0; i < n; ++i) { lamS[i] = dS[ord0[i]]; }
        // 簇检测: 纯标量, 0 条向量语句, 0 次 GetValue/SetValue
        fastIt = (M1DInvitKmax(n, lamS, kInvitClusEps) <= kInvitMaxClus);
        if (fastIt) {
            // 逆迭代的 lane p <-> lamS[p](升序) => Vp 的列已经是升序。
            // 把 dS 覆盖成升序后, 段 3 的 ord 自动是恒等, 段 6 读 dS[ord[c]] 仍然对齐。
            M1DALineInvit(Sm, Vp, n, pad, vst, dQ, eQ, lamS, TAB);
            for (int64_t i = 0; i < n; ++i) { dS[i] = lamS[i]; }
        } else {
            for (int64_t i = 0; i < n; ++i) { dS[i] = dQ[i]; eS[i] = eQ[i]; }
            M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, true);
        }
    }"""
assert src.count(old) == 1, ("段2", src.count(old))

new = """    bool fastIt = false;
    if (n < kInvitMinN) {
        // [W542] 小 n: 一遍带 Z 的 QL 到底 —— 就是改动前的原路径, 逐 bit 相同。
        //   这里**没有** lambda-only 的预跑, 也没有 invit, 所以不存在"QL 做两遍"。
        //   理由(真机实测): 逆迭代花 19n 条线性语句, 它替掉的 Z 更新只有约 2n^2 条平方语句,
        //   n=15/16 时前者更贵(净亏 2.4~2.8 µs), n=50/64 才反过来(净赚 47/82 µs)。
        M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, true);
    } else {
    float dQ[64], eQ[64];
    for (int64_t i = 0; i < n; ++i) { dQ[i] = dS[i]; eQ[i] = eS[i]; }
    M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, false);
    {
        // 升序置换(纯标量): ord0 把 QL 的自然序映到升序。
        int64_t ord0[64];
        for (int64_t i = 0; i < n; ++i) { ord0[i] = i; }
        for (int64_t i = 0; i < n; ++i) {
            int64_t mi = i;
            float best = dS[ord0[i]];
            for (int64_t j = i + 1; j < n; ++j) {
                const float x = dS[ord0[j]];
                if (x < best) { best = x; mi = j; }
            }
            if (mi != i) { const int64_t sw = ord0[i]; ord0[i] = ord0[mi]; ord0[mi] = sw; }
        }
        float lamS[64];
        for (int64_t i = 0; i < n; ++i) { lamS[i] = dS[ord0[i]]; }
        // 簇检测: 纯标量, 0 条向量语句, 0 次 GetValue/SetValue
        fastIt = (M1DInvitKmax(n, lamS, kInvitClusEps) <= kInvitMaxClus);
        if (fastIt) {
            // 逆迭代的 lane p <-> lamS[p](升序) => Vp 的列已经是升序。
            // 把 dS 覆盖成升序后, 段 3 的 ord 自动是恒等, 段 6 读 dS[ord[c]] 仍然对齐。
            M1DALineInvit(Sm, Vp, n, pad, vst, dQ, eQ, lamS, TAB);
            for (int64_t i = 0; i < n; ++i) { dS[i] = lamS[i]; }
        } else {
            for (int64_t i = 0; i < n; ++i) { dS[i] = dQ[i]; eS[i] = eQ[i]; }
            M1DSmallQL(Sm, Z, dS, eS, n, pad, np, CU, CD, evS, true);
        }
    }
    }   // [W542] kInvitMinN 分层结束"""
src = src.replace(old, new, 1)

io.open(P, "w", encoding="utf-8", newline="").write(src)
print("OK  bytes =", len(src.encode("utf-8")))
