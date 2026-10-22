#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#include <cstdio>
int main(){ 
    TPipe pipe; TBuf<TPosition::VECCALC> tb, tbI;
    pipe.InitBuffer(tb, 32768 * sizeof(float)); pipe.InitBuffer(tbI, 8192 * sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>(); LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t n = 2;
    const int64_t CB = 0, SBt = 2*(n+2), DB = SBt+(n+2), EB = DB+(n+2), ZB = EB+(n+2);
    const int64_t QL = ZB + n*n, TMPB = QL + n*n, DLAMBDAB = TMPB + n*n + 8, WB = DLAMBDAB + 2*n + 60;
    const int64_t Z1B = WB + n + 2, SBdd = Z1B + n + 2;
    const int64_t szTF = SBdd + n*n + 16;
    double d[3] = {0, -1.1262462139129639, -1.0592435121536254};
    double e[3] = {0, 0.7294865131378174};
    for(int64_t j=1;j<=n;++j) tf_set(t, DB+j, tf_mk((float)d[j]));
    for(int64_t j=1;j<n;++j) tf_set(t, EB+j, tf_mk((float)e[j]));
    for(int64_t i=1;i<=n;++i) for(int64_t j=1;j<=n;++j) tf_set(t, ZB+(i-1)*n+j, tf_mk(i==j?1.0f:0.0f));
    M1DDlaed0(t, n, DB, EB, ZB, QL, TMPB, DLAMBDAB, WB, Z1B,
              it, /*IWORKB*/0, it, /*INDXQB*/n+8, it, /*INDXB2*/2*(n+8), it, 3*(n+8), it, 4*(n+8), it, 5*(n+8),
              /*CB*/CB, /*SBt*/SBt);
    std::fprintf(stderr, "n=2 dlaed0 D: ");
    for(int64_t j=1;j<=n;++j){ TwoFloat v=tf_get(t, DB+j); fprintf(stderr, "%.10g ", (double)v.hi+(double)v.lo); }
    fprintf(stderr, "\n[analytic: -1.8230002384744712 -0.3624894875921182]\n");
    return 0;
}
