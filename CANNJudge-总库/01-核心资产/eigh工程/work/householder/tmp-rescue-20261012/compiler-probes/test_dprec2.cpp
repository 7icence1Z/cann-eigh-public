#include <cstdio>
#include <cmath>
volatile double va = 1.0, vb = 1e-17;
int main(){
    volatile double s = va + vb;
    printf("(1+1e-17)-1 = %.6e   (f64 应 ~1e-17 / f32 应为 0)\n", (double)(s - va));
    volatile double one = 1.0, three = 3.0;
    volatile double x = one / three;
    printf("1/3 = %.20f  (f64: 0.33333333333333331483)\n", (double)x);
    return 0;
}
