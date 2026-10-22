// unit_16cmp.cpp —— n=16 同输入双路对比：dlaed0(全链) vs 直接 dsteqr+补偿（应输出一致）
// 输出两路的 (w, Q) 到 stdout 供 diff。
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"

#include <cstdio>
#include <cstdlib>
#include <cmath>

namespace {

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    double next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (double)((s >> 33) & 0xFFFFFF) / 16777216.0 - 0.5;
    }
    double uni() { return next() + 0.5; }
};

}  // namespace

int main(int argc, char **argv) {
    const int64_t n = (argc > 1) ? std::atoll(argv[1]) : 16;
    const uint64_t seed = (argc > 2) ? std::strtoull(argv[2], nullptr, 10) : 3ull;

    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    // dlaed0 段
    const int64_t CB = 0, SBt = 2 * n + 2, DB = SBt + n + 2, EB = DB + n + 2;
    const int64_t ZB = EB + n + 2, QL = ZB + n * n, TMPB = QL + n * n;
    const int64_t DLAMBDAB = TMPB + n * n + 8, WB = DLAMBDAB + n + 2, Z1B = WB + n + 2;
    const int64_t SBdd = Z1B + n + 2;
    const int64_t szTF = SBdd + n * n + 16;
    pipe.InitBuffer(tb, szTF * 2 * sizeof(float));
    pipe.InitBuffer(tbI, 6 * (n + 8) * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t IWORKB = 0, INDXQB = n + 8, INDXB2 = 2 * (n + 8), INDXCB = 3 * (n + 8);
    const int64_t INDXPB = 4 * (n + 8), CTOTB = 5 * (n + 8);

    Lcg rng(seed);
    double d[67], e[67];
    d[1] = rng.next() * 4.0;
    for (int64_t j = 2; j <= n; ++j) d[j] = d[j - 1] + rng.next() * 0.4;
    for (int64_t j = 1; j <= n - 1; ++j) e[j] = (rng.next() > 0.0 ? 1.0 : -1.0) * (0.05 + rng.uni());

    // ── 路 A：dlaed0 全链 ──
    for (int64_t j = 1; j <= n; ++j) tf_set(t, DB + j, tf_mk((float)d[j]));
    for (int64_t j = 1; j <= n - 1; ++j) tf_set(t, EB + j, tf_mk((float)e[j]));
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, ZB + (i - 1) * n + j, tf_mk(i == j ? 1.0f : 0.0f));
    M1DDlaed0(t, n, DB, EB, ZB, QL, TMPB, DLAMBDAB, WB, Z1B,
              it, IWORKB, it, INDXQB, it, INDXB2, it, INDXCB, it, INDXPB, it, CTOTB,
              CB, SBt);

    // ── 路 B：单叶（另取 D/E 槽：EB 复制段不动。用 DB2 = TMPB 段（叶子阶段 TMPB 已用完））
    // 简化：路 B 复制 d/e 到 DLAMBDAB/WB 槽临时，用 TMPB 的后半作 Z
    // 重置 RNG 同 seed 再生成一遍（两路输入必须同数据）
    Lcg rng2(seed);

    // ── 路 B 独立段：TMPB 作 Z2(16×16)，DLAMBDAB 作 D，WB 作 E，SBdd 作 C，SBdd+n+4 作 S
    const int64_t DB2 = DLAMBDAB, EB2 = WB, Z2 = TMPB, CB2 = SBdd, SBt2 = SBdd + n + 4;
    double d2[67], e2[67];
    d2[1] = rng2.next() * 4.0;
    for (int64_t j = 2; j <= n; ++j) d2[j] = d2[j - 1] + rng2.next() * 0.4;
    for (int64_t j = 1; j <= n - 1; ++j) e2[j] = (rng2.next() > 0.0 ? 1.0 : -1.0) * (0.05 + rng2.uni());
    for (int64_t j = 1; j <= n; ++j) tf_set(t, DB2 + j, tf_mk((float)d2[j]));
    for (int64_t j = 1; j <= n - 1; ++j) tf_set(t, EB2 + j, tf_mk((float)e2[j]));
    M1DDsteqr(t, Z2, DB2, EB2, CB2, SBt2, n, n);
    int32_t ord[67];
    for (int64_t k2 = 1; k2 <= n; ++k2) ord[k2] = (int32_t)k2;
    for (int64_t a = 1; a <= n; ++a)
        for (int64_t b = 1; b < n; ++b) {
            if (tf_get(t, DB2 + b + 1).hi < tf_get(t, DB2 + b).hi) {
                const TwoFloat da = tf_get(t, DB2 + b);
                tf_set(t, DB2 + b, tf_get(t, DB2 + b + 1));
                tf_set(t, DB2 + b + 1, da);
                const int32_t oa = ord[b]; ord[b] = ord[b + 1]; ord[b + 1] = oa;
            }
        }
    {
        TwoFloat colbuf[67];
        for (int64_t kk = 1; kk <= n; ++kk) {
            const int32_t src = ord[kk];
            for (int64_t r = 1; r <= n; ++r) colbuf[r - 1] = tf_get(t, Z2 + (r - 1) * n + src);
            for (int64_t r = 1; r <= n; ++r) tf_set(t, Z2 + (r - 1) * n + kk, colbuf[r - 1]);
        }
    }

    // 打 diff
    const char *tagA = "A(dlaed0)";
    const char *tagB = "B(leaf)";
    std::printf("== %s ==\n", tagA);
    for (int64_t j = 1; j <= n; ++j) {
        const TwoFloat v = tf_get(t, DB + j);
        std::printf("%.17g\n", (double)v.hi + (double)v.lo);
    }
    std::printf("== %s ==\n", tagB);
    for (int64_t j = 1; j <= n; ++j) {
        const TwoFloat v = tf_get(t, DB2 + j);
        std::printf("%.17g\n", (double)v.hi + (double)v.lo);
    }
    int64_t nbadz = 0;
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j) {
            const TwoFloat va = tf_get(t, ZB + (i - 1) * n + j);
            const TwoFloat vb = tf_get(t, Z2 + (i - 1) * n + j);
            const float x = va.hi - vb.hi;
            if (x != x || (x > 1e-4f || x < -1e-4f)) nbadz += 1;
        }
    std::printf("Z diff count = %lld\n", (long long)nbadz);
    return 0;
}
