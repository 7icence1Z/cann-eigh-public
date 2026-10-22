// unit_dlaed1_min.cpp —— dlaed1 双段同输入双路对比：kernel vs 蓝本约定（最小复现件）
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    (void)argc; (void)argv;
    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    pipe.InitBuffer(tb, 8192 * sizeof(float));
    pipe.InitBuffer(tbI, 1024 * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t n = 4, n1 = 1;
    const int64_t DB = 0, ZB = 32, DLAMBDAB = 64, WB = 160, Q2B = 224, Qb = 448, SB = 640;
    const int64_t INDXQB = 0, INDXB = 32, INDXCB = 64, INDXPB = 96, CTOTB = 128;
    double D[5] = {0, -1.83530855178833, -1.6175897121429443, 0.08175685256719589, 2.1099019050598145};
    double Q[5][5] = {
        {0,1,0,0,0},{0,0,1,0,0},{0,0,0,1,0},{0,0,0,0,1},{0,1,0,0,0},
    };
    double rho = 1.2612751260757446;
    int32_t iq[5] = {0, 1, 1, 1, 1};
    for (int64_t i = 1; i <= n; ++i) {
        tf_set(t, DB + i, tf_mk((float)D[i]));
        tf_set(t, ZB + i, tf_mk(0.0f));
        tf_set(t, DLAMBDAB + i, tf_mk(0.0f));
        tf_set(t, WB + i, tf_mk(0.0f));
        it.SetValue(INDXQB + i, iq[i]);
        it.SetValue(INDXB + i, 0);
        it.SetValue(INDXCB + i, 0);
        it.SetValue(INDXPB + i, 0);
        it.SetValue(CTOTB + i, 0);
    }
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j) tf_set(t, Qb + (i - 1) * n + j, tf_mk((float)Q[i][j]));
    TwoFloat rv = tf_mk((float)rho);
    std::fprintf(stderr, "S1 pre-laed2\n");
    // 手动构造 Z（dlaed1 前半）：
    for (int64_t i = 1; i <= n1; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (n1 - 1) * n + i));
    for (int64_t i = n1+1; i <= n; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (n1) * n + i));
    std::fprintf(stderr, "S1.5 Z built\n");
    int64_t k = 0;
    M1DDlaed2(n, n1, t, DB, Qb, it, INDXQB, rv, ZB, 0,
              DLAMBDAB, WB, Q2B, it, INDXB, it, INDXCB, it, INDXPB, it, CTOTB, k);
    std::fprintf(stderr, "S2 post-laed2 k=%lld\n", (long long)k);
    for (int64_t i = 1; i <= n; ++i)
        std::fprintf(stderr, "KD[%lld]=%.9g KIQ=%d\n", (long long)i,
                     (double)tf_get(t, DB + i).hi + (double)tf_get(t, DB + i).lo, it.GetValue(INDXQB + i));
    std::printf("[min] done\n");
    return 0;
}
