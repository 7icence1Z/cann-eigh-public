// 与 unit_dlaed0 完全一致布局/流程 but 只跑 n=2 (case#3) —— 复现多 case 环境的 bug
#include "../../../submit/code/op_kernel/linalg_eigh.cpp"
#include <cstdio>
#include <cstdlib>
namespace { struct Lcg { uint64_t s; explicit Lcg(uint64_t seed):s(seed){}
    double next(){ s=s*6364136223846793005ull+1442695040888963407ull; return (double)((s>>33)&0xFFFFFF)/16777216.0-0.5; }
    double uni(){ return next()+0.5; } }; }
int main(){
    const uint64_t seed=5; const int64_t nCases=40;
    TPipe pipe; TBuf<TPosition::VECCALC> tb, tbI;
    int64_t ns[64], cases=0;
    Lcg rngA(seed);
    for(int64_t c=0;c<nCases;++c) ns[cases++] = 1 + (int64_t)(rngA.uni()*64);
    int64_t nmax=0; for(int64_t c=0;c<cases;++c) if(ns[c]>nmax) nmax=ns[c];
    const int64_t nn=nmax;
    const int64_t CB=0, SBt=2*(nn+2), DB=SBt+(nn+2);
    const int64_t EB=DB+nn+2, ZB=EB+nn+2, QL=ZB+nn*nn;
    const int64_t TMPB=QL+nn*nn, DLAMBDAB=TMPB+nn*nn+8, WB=DLAMBDAB+2*nn+60;
    const int64_t Z1B=WB+nn+2, SBdd=Z1B+nn+2;
    const int64_t szTF=SBdd+nn*nn+16;
    pipe.InitBuffer(tb, szTF*2*sizeof(float)); pipe.InitBuffer(tbI, 6*(nn+8)*sizeof(int32_t));
    LocalTensor<float> t=tb.Get<float>(); LocalTensor<int32_t> it=tbI.Get<int32_t>();
    const int64_t IWORKB=0, INDXQB=nn+8, INDXB2=2*(nn+8), INDXCB=3*(nn+8), INDXPB=4*(nn+8), CTOTB=5*(nn+8);
    Lcg rng(seed);
    // 主循环跑到 case#3 (index 2, n=2)：
    for(int64_t c=0;c<nCases;++c){
        const int64_t n=ns[c];
        double d[67], e[67];
        d[1]=rng.next()*4.0;
        for(int64_t j=2;j<=n;++j) d[j]=d[j-1]+rng.next()*0.4;
        for(int64_t j=1;j<=n-1;++j) e[j]=(rng.next()>0.0?1.0:-1.0)*(0.05+rng.uni());
        for(int64_t j=1;j<=n;++j) tf_set(t,DB+j,tf_mk((float)d[j]));
        for(int64_t j=1;j<=n-1;++j) tf_set(t,EB+j,tf_mk((float)e[j]));
        for(int64_t i=1;i<=n;++i) for(int64_t j=1;j<=n;++j) tf_set(t,ZB+(i-1)*n+j,tf_mk(i==j?1.0f:0.0f));
        M1DDlaed0(t,n,DB,EB,ZB,QL,TMPB,DLAMBDAB,WB,Z1B,
                  it,IWORKB,it,INDXQB,it,INDXB2,it,INDXCB,it,INDXPB,it,CTOTB,CB,SBt);
        if(n==2){
            fprintf(stderr,"n=2 (case %lld) D = ",(long long)c);
            for(int64_t j=1;j<=n;++j){ TwoFloat v=tf_get(t,DB+j); fprintf(stderr,"%.10g ",(double)v.hi+(double)v.lo); }
            fprintf(stderr,"\n[analytic -1.8230002384744712 -0.3624894875921182]\n");
        }
    }
    return 0;
}
