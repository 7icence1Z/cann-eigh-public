#include <cstdio>
#include <cmath>
extern "C" {
__attribute__((noinline)) float force_no_opt(float x){ asm volatile("" : "+r"(x)); return x; }
__attribute__((noinline)) float twosum_err(float a,float b,float* s_out){
    float s=a+b; s=force_no_opt(s);
    float v=s-a; v=force_no_opt(v);
    float e=(a-(s-v))+(b-v); e=force_no_opt(e);
    *s_out=s; return e; }
}
// 1 + 2^-24 : NOT representable in fp32 -> genuine rounding, e must be 2^-24
int main(){
    float a=1.0f, b=5.9604645e-8f; // 2^-24
    float s,e; e=twosum_err(a,b,&s);
    printf("a=1 b=2^-24 (2^-24=%.10g)\n", (double)b);
    printf("  s=%.10g  e=%.10g\n", (double)s, (double)e);
    printf("  RESULT: %s\n", (e!=0.0f) ? "COMPENSATION ALIVE (e nonzero) -> TwoSum works" : "COMPENSATION DEAD (e==0) -> TwoSum broken");
    return 0;
}
