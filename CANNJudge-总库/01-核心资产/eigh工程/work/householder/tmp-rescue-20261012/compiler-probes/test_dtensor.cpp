#include "kernel_operator.h"
using namespace AscendC;
__aicore__ inline void TestDTensor() {
    TPipe pipe;
    TBuf<TPosition::VECCALC> tD;
    pipe.InitBuffer(tD, 64 * sizeof(double));
    LocalTensor<double> D = tD.Get<double>();      // ← 关键：double LocalTensor 是否可用
    D.SetValue(0, 1.0);
    D.SetValue(1, 2.0);
    double s = D.GetValue(0) + D.GetValue(1);
    (void)s;
}
