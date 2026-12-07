#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline double TestDoubleOps(double a, double b) {
    double s = a + b;
    double m = a * b;
    double d = a / b;
    double q = sqrt(s * s + m * m);   // double sqrt
    return s + m + d + q;
}
__aicore__ inline float TestDoubleToFloat(double a) { return (float)a; }
