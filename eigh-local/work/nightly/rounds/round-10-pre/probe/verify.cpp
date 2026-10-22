#include <cstdio>
#include <cmath>
extern "C" {
__attribute__((noinline)) float force_no_opt(float x){ asm volatile("" : "+r"(x)); return x; }
__attribute__((noinline)) float twosum_err(float a,float b,float* s_out){
    float s=a+b; s=force_no_opt(s);
    float v=s-a; v=force_no_opt(v);
    float e=(a-(s-v))+(b-v); e=force_no_opt(e);
    *s_out=s; return e; }
__attribute__((noinline)) float twoprod_err(float a,float b,float* p_out){
    float p=a*b; p=force_no_opt(p);
    float e=__builtin_fmaf(a,b,-p); e=force_no_opt(e);
    *p_out=p; return e; }
}
int main(){
    // hard case: a=1, b=tiny  -> classic TwoSum stress
    float a=1.0f, b=1.1920929e-7f;  // 2^-23
    float s,e; e=twosum_err(a,b,&s);
    printf("TwoSum(1, 2^-23): s=%.10g e=%.10g   (expect e=%.10g)\n", s, e, (double)b);
    // TwoProd exact low part via FMA
    float x=1.0f+1.1920929e-7f, y=1.0f-5.9604645e-8f, p,pe;
    pe=twoprod_err(x,y,&p);
    printf("TwoProd: p=%.10g err=%.10g  exactlow=%.10g\n", p, pe, (double)((double)x*(double)y-(double)p));
    // does fmaf actually give exact residual?
    float q = x*y; float r = __builtin_fmaf(x,y,-q);
    printf("FMA residual r=%.10g  nonzero=%d\n", r, r!=0.0f);
    return 0;
}
