#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#include <cstdio>
int main(){
    // 与 unit_dlaed0.cpp 完全同布局（nmax=64），但只跑一个 n=2 case
    TPipe pipe; TBuf<TPosition::VECCALC> tb, tbI;
    const int64_t nn = 64;
    const int64_t CB = 0, SBt = 2*(nn+2), DB = SBt+(nn+2);
    const int64_t EB = DB+nn+2, ZB = EB+nn+2, QL = ZB+nn*nn;
    const int64_t TMPB = QL + nn*nn, DLAMBDAB = TMPB + nn*nn + 8, WB = DLAMBDAB + 2*nn + 60;
    const int64_t Z1B = WB + nn + 2, SBdd = Z1B + nn + 2;
    const int64_t szTF = SBdd + nn*nn + 16;
    pipe.InitBuffer(tb, szTF * 2 * sizeof(float));
    pipe.InitBuffer(tbI, 6*(nn+8)*sizeof(int32_t));
    LocalTensor<float> t = tb.Get<float>(); LocalTensor<int32_t> it = tbI.Get<int32_t>();
    const int64_t IWORKB = 0, INDXQB = nn+8, INDXB2 = 2*(nn+8), INDXCB = 3*(nn+8), INDXPB = 4*(nn+8), CTOTB = 5*(nn+8);
    const int64_t n = 2;
    double d[3] = {0, -1.1262462139129639, -1.0592435121536254};
    double e[3] = {0, 0.7294865131378174};
    for(int64_t j=1;j<=n;++j) tf_set(t, DB+j, tf_mk((float)d[j]));
    for(int64_t j=1;j<n;++j) tf_set(t, EB+j, tf_mk((float)e[j]));
    for(int64_t i=1;i<=n;++i) for(int64_t j=1;j<=n;++j) tf_set(t, ZB+(i-1)*n+j, tf_mk(i==j?1.0f:0.0f));
    for(int64_t j=1;j<=6*(nn+8);++j) it.SetValue(j-1, 0);
    M1DDlaed0(t, n, DB, EB, ZB, QL, TMPB, DLAMBDAB, WB, Z1B,
              it, IWORKB, it, INDXQB, it, INDXB2, it, INDXCB, it, INDXPB, it, CTOTB,
              CB, SBt);
    std::fprintf(stderr, "n2@max64 D: ");
    for(int64_t j=1;j<=n;++j){ TwoFloat v = tf_get(t, DB+j); fprintf(stderr, "%.10g ", (double)v.hi+(double)v.lo); }
    fprintf(stderr, "\n[analytic -1.8230002384744712 -0.3624894875921182]\n");
    return 0;
}
