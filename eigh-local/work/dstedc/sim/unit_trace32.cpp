// unit_trace32.cpp —— 复现 dlaed1 对拍 n1=1 NaN 失败例（n=4, n1=1, seed 7 case），
//   把输入直接喂给 M1DDlaed2，trace 内核侧 [K, DLAMBDA(1..n), W(1..n), INDX, COLTYP1..4]。
//   参照（蓝本 dlaed2 同输入输出）：K=4, W=[0.334573,0.115791,-0.217881,-0.267828], INDX=[1..4]。
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"

#include <cstdio>
#include <cstdlib>

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    pipe.InitBuffer(tb, 4096 * sizeof(float));
    pipe.InitBuffer(tbI, 1024 * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();

    const int64_t n = 4, n1 = 1;
    const int64_t DB = 0, ZB = 32, DLAMBDAB = 64, WB = 160, Q2B = 224, Qb = 384;
    const int64_t INDXQB = 0, INDXB = 32, INDXCB = 64, INDXPB = 96, CTOTB = 128;

    double D[8] = {0, -1.8353085517883301, -1.6175897121429443, 0.081756852567195892, 2.1099019050598145,};
    // Q 来自 unit_dlaed1.txt case（row 主序 4x4，逐格原值）
    double Q[5][5] = {
        {0, 1, 0, 0, 0},
        {0, 0, 1, 0, 0},
        {0, 0, 0, 1, 0},
        {0, 0, 0, 0, 1},
        {0, 1, 0, 0, 0},
    };
    double rho = 1.2612751260757446;
    int32_t iq[5] = {0, 1, 1, 1, 1};

    for (int64_t i = 1; i <= n; ++i) {
        tf_set(t, DB + i, tf_mk((float)D[i]));
        it.SetValue(INDXQB + i, iq[i]);
        it.SetValue(INDXB + i, 0);
        it.SetValue(INDXCB + i, 0);
        it.SetValue(INDXPB + i, 0);
        it.SetValue(CTOTB + i, 0);
        tf_set(t, DLAMBDAB + i, tf_mk(0.0f));
        tf_set(t, WB + i, tf_mk(0.0f));
    }
    std::fprintf(stderr, "S1 init done\n");
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j)
            tf_set(t, Qb + (i - 1) * n + j, tf_mk((float)Q[i][j]));
    std::fprintf(stderr, "S2 Q set done\n");

    // Z 由 dlaed1 构造：Z(1..n1)=Q(n1,·)；Z(n1+1..n)=Q(n1+1,·)
    TwoFloat rhoTF = tf_mk((float)rho);
    for (int64_t i = 1; i <= n1; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (n1 - 1) * n + i));
    for (int64_t i = n1 + 1; i <= n; ++i)
        tf_set(t, ZB + i, tf_get(t, Qb + (n1) * n + i));

    std::fprintf(stderr, "S3 Z set done\n");

    int64_t k = 0;
    M1DDlaed2(n, n1, t, DB, Qb, it, INDXQB, rhoTF, ZB, 0,
              DLAMBDAB, WB, Q2B, it, INDXB, it, INDXCB, it, INDXPB, it, CTOTB, k);

    std::fprintf(stderr, "S4 laed2 done\n");

    std::fprintf(stderr, "TRACE K=%lld\n", (long long)k);
    for (int64_t i = 1; i <= n; ++i)
        std::fprintf(stderr, "TDLAM[%lld]=%.9g TW[%lld]=%.9g TINDX=%d CTOT=%d\n",
                     (long long)i, (double)tf_get(t, DLAMBDAB + i).hi, (long long)i,
                     (double)tf_get(t, WB + i).hi, it.GetValue(INDXB + i), it.GetValue(CTOTB + i));
    std::printf("[trace] done\n");
    return 0;
}
