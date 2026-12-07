// 第14轮方向①：tf_add_f / tf_mul_f / tf_sqrt / tf_div 四算子自检（x86 对照）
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
static inline TwoFloat tf_mul_f(TwoFloat a,float b){ TwoFloat p=tf_two_prod(a.hi,b); return tf_two_sum(p.hi,p.lo+a.lo*b); }
static inline TwoFloat tf_sqrt(TwoFloat a){
    const float y0=sqrtf(a.hi); const float num=a.hi+a.lo;
    const float y1=0.5f*(y0+num/y0); const float y2=0.5f*(y1+num/y1);
    TwoFloat r1=tf_two_prod(y2,y2); TwoFloat resid=tf_sub(a,r1);
    return tf_two_sum(y2, resid.hi/(2.0f*y2));
}
static inline TwoFloat tf_div(TwoFloat a,TwoFloat b){
    const float q0=a.hi/b.hi; TwoFloat r=tf_sub(a,tf_mul_f(b,q0));
    const float c=r.hi/b.hi; return tf_two_sum(q0,c);
}
int main(){
    const float E24=5.9604644775390625e-08f;
    float code=0.0f;
    // D1: tf_add_f({1,2^-24}, 2^-24) 期望 {1.0f, 2^-23}
    { TwoFloat a; a.hi=1.0f; a.lo=E24; TwoFloat r=tf_add_f(a,E24);
      bool ok = (r.hi==(1.0f+1.1920928955078125e-07f)) && (r.lo==0.0f);
      printf("D1 tf_add_f : hi=%.17g lo=%.17g  %s\n", r.hi, r.lo, ok?"OK":"FAIL");
      if(!ok) code+=1.0f; }
    // D2: tf_mul_f({1+2^-12}, 1-2^-12) 期望 {1-2^-24, 0}
    { TwoFloat a=tf_mk(1.0f+1.0f/4096.0f); TwoFloat r=tf_mul_f(a, 1.0f-1.0f/4096.0f);
      bool ok = (r.hi==(1.0f-E24)) && (r.lo==0.0f);
      printf("D2 tf_mul_f : hi=%.17g lo=%.17g  %s\n", r.hi, r.lo, ok?"OK":"FAIL");
      if(!ok) code+=2.0f; }
    // D3: tf_sqrt(2) → r²≈2，残差 e=(p.hi-2)+p.lo，|e| ≤ 1e-13
    { TwoFloat r=tf_sqrt(tf_mk(2.0f)); TwoFloat p=tf_mul(r,r);
      float e=(p.hi-2.0f)+p.lo; if(e<0)e=-e;
      bool ok = (e<=1e-13f);
      printf("D3 tf_sqrt  : hi=%.17g lo=%.17g  |r*r-2|=%.6g (exact r=%.17g)  %s\n",
             r.hi, r.lo, e, sqrt(2.0), ok?"OK":"FAIL");
      if(!ok) code+=4.0f; }
    // D4: tf_div(1,3) → 3*r≈1，残差 e=(p.hi-1)+p.lo，|e| ≤ 1e-13
    { TwoFloat r=tf_div(tf_mk(1.0f), tf_mk(3.0f)); TwoFloat p=tf_mul_f(r,3.0f);
      float e=(p.hi-1.0f)+p.lo; if(e<0)e=-e;
      bool ok = (e<=1e-13f);
      printf("D4 tf_div   : hi=%.17g lo=%.17g  |3*r-1|=%.6g  %s\n", r.hi, r.lo, e, ok?"OK":"FAIL");
      if(!ok) code+=8.0f; }
    printf("\ncode_x86 = %.0f   (K = 6e6*(1+code) = %.0f 步)\n", code, 6e6*(1.0+code));
    return 0;
}
