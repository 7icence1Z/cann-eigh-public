// n=2 leaf 直接调 dsteqr 有 trace（模仿 dlaed0 leaf 调用）
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#include <cstdio>
namespace { struct Lcg { uint64_t s; explicit Lcg(uint64_t b):s(b){}
  double next(){ s=s*6364136223846793005ull+1442695040888963407ull; return (double)((s>>33)&0xFFFFFF)/16777216.0-0.5; }
  double uni(){ return next()+0.5; } }; }
int main(){
    const uint64_t seed=5; TPipe pipe; TBuf<TPosition::VECCALC> tb, tbI;
    const int64_t nn=64;
    const int64_t CB=0, SBt=2*(nn+2), DB=SBt+(nn+2);
    const int64_t EB=DB+nn+2, ZB=EB+nn+2, QL=ZB+nn*nn;
    const int64_t TMPB=QL+nn*nn, DLAMBDAB=TMPB+nn*nn+8, WB=DLAMBDAB+2*nn+60;
    const int64_t Z1B=WB+nn+2, SBdd=Z1B+nn+2;
    pipe.InitBuffer(tb,(SBdd+nn*nn+16)*2*sizeof(float)); pipe.InitBuffer(tbI,6*(nn+8)*sizeof(int32_t));
    LocalTensor<float> t=tb.Get<float>(); LocalTensor<int32_t> it=tbI.Get<int32_t>();
    // 复现 case0(n=52) → case1(n=61) → case2(n=2) 的 leaf dsteqr 结果
    Lcg rng(seed);
    int64_t ns[3]={52,61,2};
    double dprev[67], eprev[67];
    for(int64_t c=0;c<3;++c){
        int64_t n=ns[c];
        double d[67], e[67];
        d[1]=rng.next()*4.0;
        for(int64_t j=2;j<=n;++j) d[j]=d[j-1]+rng.next()*0.4;
        for(int64_t j=1;j<=n-1;++j) e[j]=(rng.next()>0.0?1.0:-1.0)*(0.05+rng.uni());
        // dlaed0 的 leaf：直接 M1DDsteqr(n)
        M1DDsteqr(t, TMPB, DB, EB, CB, SBt, n, n);
        fprintf(stderr,"case%lld n=%lld λ: ",(long long)c,(long long)n);
        for(int64_t j=1;j<=n;++j){ TwoFloat v=tf_get(t,DB+j); fprintf(stderr,"%.10g ",(double)v.hi+(double)v.lo); }
        if(c<2) fprintf(stderr,"\n");
        for(int64_t j=1;j<=n;++j){dprev[j]=d[j];eprev[j]=e[j];}
    }
    fprintf(stderr,"\n[n=2 analytic: λ = [-1.8230002384744712, -0.3624894875921182]\n");
    return 0;
}
