// 复现 kernel 的 three 个 two-float 基础算子自检（x86 对照）
#include <cstdio>
#include <cmath>
struct TwoFloat { float hi, lo; };
static inline TwoFloat tf_mk(float h){ TwoFloat r; r.hi=h; r.lo=0.0f; return r; }
static inline TwoFloat tf_two_sum(float a,float b){ TwoFloat r; r.hi=a+b; const float bv=r.hi-a, av=r.hi-bv; r.lo=(a-av)+(b-bv); return r; }
static inline TwoFloat tf_two_prod(float a,float b){
    const float SPLIT=4097.0f; TwoFloat r; r.hi=a*b;
    float ca=SPLIT*a, da=ca-a, ah=ca-da, al=a-ah;
    float cb=SPLIT*b, db=cb-b, bh=cb-db, bl=b-bh;
    r.lo=(((ah*bh-r.hi)+ah*bl+al*bh)+al*bl); return r;
}
static inline TwoFloat tf_quick_two_sum(float a,float b){ TwoFloat r; r.hi=a+b; r.lo=b-(r.hi-a); return r; }
static inline TwoFloat tf_add(TwoFloat a,TwoFloat b){ TwoFloat s=tf_two_sum(a.hi,b.hi); TwoFloat t=tf_two_sum(a.lo,b.lo);
    float s2=s.lo+t.hi; TwoFloat q1=tf_quick_two_sum(s.hi,s2); float s3=q1.lo+t.lo; return tf_quick_two_sum(q1.hi,s3); }
static inline TwoFloat tf_add_f(TwoFloat a,float b){ TwoFloat s=tf_two_sum(a.hi,b); return tf_two_sum(s.hi,s.lo+a.lo); }
static inline TwoFloat tf_sub(TwoFloat a,TwoFloat b){ TwoFloat nb; nb.hi=-b.hi; nb.lo=-b.lo; return tf_add(a,nb); }
static inline TwoFloat tf_mul(TwoFloat a,TwoFloat b){
    TwoFloat p=tf_two_prod(a.hi,b.hi); TwoFloat t1=tf_two_prod(a.hi,b.lo); TwoFloat t2=tf_two_prod(a.lo,b.hi);
    TwoFloat u=tf_add(t1,t2); TwoFloat s=tf_add_f(p,u.hi); TwoFloat r; r.hi=s.hi; r.lo=s.lo+u.lo; return tf_two_sum(r.hi,r.lo);
}
int main(){
    const float E24 = 5.9604644775390625e-08f;
    const float TH  = E24*0.01f;
    float bad=0.0f;
    // A
    { TwoFloat pp=tf_two_prod(1.0f+1.0f/4096.0f, 1.0f+1.0f/4096.0f);
      float e=pp.lo-E24; if(e<0)e=-e;
      printf("A: hi=%.17g lo=%.17g e=%.6g  %s\n", pp.hi, pp.lo, e, (e<=TH)?"OK":"FAIL");
      if(!(e<=TH)) bad+=1.0f; }
    // B
    { TwoFloat xx; xx.hi=1.0f; xx.lo=E24; TwoFloat dd=tf_sub(xx,tf_mk(1.0f));
      float e=dd.hi-E24; if(e<0)e=-e;
      printf("B: hi=%.17g lo=%.17g e=%.6g  %s\n", dd.hi, dd.lo, e, (e<=TH)?"OK":"FAIL");
      if(!(e<=TH)) bad+=2.0f; }
    // C
    { TwoFloat mm=tf_mul(tf_mk(1.0f+1.0f/4096.0f), tf_mk(1.0f-1.0f/4096.0f));
      float e=mm.lo+E24; if(e<0)e=-e;
      printf("C: hi=%.17g lo=%.17g e=%.6g  %s\n", mm.hi, mm.lo, e, (e<=TH)?"OK":"FAIL");
      if(!(e<=TH)) bad+=4.0f; }
    printf("bad_x86 = %.0f  (TH=%.6g)\n", bad, TH);
    printf("check: A12^2 exact=%.20g  fl=%.17g\n", (double)(1.0+1.0/4096)*(1.0+1.0/4096), (double)((1.0f+1.0f/4096.0f)*(1.0f+1.0f/4096.0f)));
    return 0;
}
