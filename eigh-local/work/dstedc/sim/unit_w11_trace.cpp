// unit_w11_trace.cpp —— 直接跑 M1DDlaed2 于 n=11,n1=1 失败例，trace W/DLAMBDA/K/INDX
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#include <cstdio>
#include <cstdlib>
static const char * InFile = "/tmp/failed_case.txt";
int main(int argc, char **argv) { (void)argv;
    FILE *fin = fopen(InFile, "r");
    if(!fin){ fprintf(stderr,"open fail\n"); return 1; }
    double rho; int n, n1;
    fscanf(fin,"%d %d %lf",&n,&n1,&rho);
    double D[16], Q[16][16]; int iq[16];
    for(int i=1;i<=n;++i) fscanf(fin,"%lf",&D[i]);
    for(int i=1;i<=n;++i) fscanf(fin,"%d",&iq[i]);
    for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) fscanf(fin,"%lf",&Q[i][j]);
    fclose(fin);
    TPipe pipe;
    TBuf<TPosition::VECCALC> tb, tbI;
    pipe.InitBuffer(tb, 32768 * sizeof(float));
    pipe.InitBuffer(tbI, 8192 * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>();
    LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t DB = 0, ZB = 64, DLAMBDAB = 128, WB = 288, Q2B = 512, Qb = 2048;
    const int64_t INDXQB = 0, INDXB = 64, INDXCB = 128, INDXPB = 256, CTOTB = 512;
    for (int64_t i = 1; i <= n; ++i) {
        tf_set(t, DB + i, tf_mk((float)D[i]));
        tf_set(t, ZB + i, tf_mk(0.0f));
        tf_set(t, DLAMBDAB + i, tf_mk(0.0f));
        tf_set(t, WB + i, tf_mk(0.0f));
        it.SetValue(INDXQB + i, iq[i]);
    }
    for (int64_t i = 1; i <= n; ++i)
        for (int64_t j = 1; j <= n; ++j) tf_set(t, Qb + (i - 1) * n + j, tf_mk((float)Q[i][j]));
    // Z 构造（dlaed1 前半）
    for (int64_t i = 1; i <= n1; ++i) tf_set(t, ZB + i, tf_get(t, Qb + (n1-1)*n + i));
    for (int64_t i = n1+1; i <= n; ++i) tf_set(t, ZB + i, tf_get(t, Qb + (n1)*n + i));
    std::fprintf(stderr, "-- Z after build --\n");
    for (int64_t i = 1; i <= n; ++i)
        std::fprintf(stderr, "Z[%lld]=%.9g\n", (long long)i,
                     (double)tf_get(t, ZB + i).hi + (double)tf_get(t, ZB + i).lo);
    TwoFloat rv = tf_mk((float)rho);
    std::fprintf(stderr, "S1 pre-laed2\n");
    int64_t k = 0;
    M1DDlaed2(n, n1, t, DB, Qb, it, INDXQB, rv, ZB, 0,
              DLAMBDAB, WB, Q2B, it, INDXB, it, INDXCB, it, INDXPB, it, CTOTB, k);
    std::fprintf(stderr, "S2 post-laed2 k=%lld\n", (long long)k);
    std::fprintf(stderr, "-- INDX/INDXC/INDXP --\n");
    for (int64_t i = 1; i <= n; ++i)
        std::fprintf(stderr, "INDX[%lld]=%d INDXC=%d INDXP=%d\n", (long long)i,
                     it.GetValue(INDXB + i), it.GetValue(INDXCB + i), it.GetValue(INDXPB + i));
    std::fprintf(stderr, "-- COLTYP(1..n) --\n");
    for (int64_t i = 1; i <= n; ++i) std::fprintf(stderr, "%d ", it.GetValue(CTOTB + i));
    std::fprintf(stderr, "\n");
    for (int64_t i = 1; i <= k; ++i)
        std::fprintf(stderr, "KW[%lld]=%.9g  KDLAM=%.9g  KINDX=%d\n", (long long)i,
                     (double)tf_get(t, WB + i).hi + (double)tf_get(t, WB + i).lo,
                     (double)tf_get(t, DLAMBDAB + i).hi, it.GetValue(INDXB + i));
    std::printf("[w11] done\n");
    return 0;
}
