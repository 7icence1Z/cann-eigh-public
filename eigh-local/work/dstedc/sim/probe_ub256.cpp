// probe_ub256.cpp —— 复现 n=256 的完整 UB 分配集，检查 tVbRow 的 DMA 是否与其它缓冲区重叠
#include <cstdio>
#include <cstring>
#include <vector>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"

using namespace AscendC;

static constexpr int N = 256;

__global__ __aicore__ void probe_kernel(GM_ADDR srcG) {
    TPipe pipe;
    // 与 kernel 相同的分配顺序与大小（n=256）
    TBuf<TPosition::VECCALC> tA, tQ, tw, tM1, tI, tS, tVbRow;
    pipe.InitBuffer(tA, N * sizeof(float));            // aUbFloats=n
    pipe.InitBuffer(tQ, N * sizeof(float));            // qUbFloats=n
    pipe.InitBuffer(tw, N * sizeof(float));            // n
    pipe.InitBuffer(tM1, 8 * sizeof(float));           // m1Floats=8
    pipe.InitBuffer(tI, 6 * (N + 8) * sizeof(int32_t));// iFloats
    pipe.InitBuffer(tS, (24 * N + 160) * sizeof(float));
    pipe.InitBuffer(tVbRow, (uint32_t)(N * 32));
    LocalTensor<float> sUb = tS.Get<float>();
    LocalTensor<float> row = tVbRow.Get<float>();

    // 用哨兵填充 tS
    for (int i = 0; i < (24 * N + 160); ++i) sUb.SetValue(i, 12345.0f);

    // 行搬入
    GlobalTensor<float> srcRow;
    srcRow.SetGlobalBuffer((__gm__ float*)srcG, (uint32_t)(2 * N));
    DataCopyExtParams cp((uint16_t)N, (uint32_t)8, (uint32_t)0, (uint32_t)0, (uint32_t)0);
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
    DataCopyPad(row, srcRow, cp, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    int badRow = 0;
    for (int r = 0; r < N; ++r)
        if (row.GetValue(8 * r) != (float)r || row.GetValue(8 * r + 1) != (float)r + 0.5f) ++badRow;
    // tS 是否被 DMA 破坏？
    int badS = 0;
    for (int i = 0; i < (24 * N + 160); ++i) if (sUb.GetValue(i) != 12345.0f) ++badS;
    std::printf("PROBE_UB256 badRow=%d badS=%d\n", badRow, badS);
}

int main() {
    std::vector<float> h(2 * N, 0.0f);
    for (int r = 0; r < N; ++r) { h[2 * r] = (float)r; h[2 * r + 1] = (float)r + 0.5f; }
    GM_ADDR s = (GM_ADDR)AscendC::GmAlloc(2 * N * sizeof(float));
    std::memcpy(s, h.data(), 2 * N * sizeof(float));
    ICPU_RUN_KF(probe_kernel, 1u, s);
    return 0;
}
