// probe_row256.cpp —— 验证 n=256 单行 two-float 连续搬入 UB 的落位（blockCount=256, blockLen=8, srcStride=0, dstStride=0）
#include <cstdio>
#include <cstring>
#include <vector>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"

using namespace AscendC;

static constexpr int N = 256;   // 256 个 two-float（= 一行 VB）

__global__ __aicore__ void probe_kernel(GM_ADDR srcG) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> t1;
    pipe.InitBuffer(t1, N * 32);   // n*32 字节
    LocalTensor<float> row = t1.Get<float>();

    GlobalTensor<float> srcRow;
    srcRow.SetGlobalBuffer((__gm__ float*)srcG, (uint32_t)(2 * N));
    DataCopyExtParams cp((uint16_t)N, (uint32_t)8, (uint32_t)0, (uint32_t)0, (uint32_t)0);
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
    DataCopyPad(row, srcRow, cp, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    // 期望：元素 r 的 hi 落在 [8r]，lo 落在 [8r+1]
    int bad8 = 0, bad2 = 0;
    for (int r = 0; r < N; ++r) {
        if (row.GetValue(8 * r) != (float)r || row.GetValue(8 * r + 1) != (float)(r) + 0.5f) ++bad8;
        if (row.GetValue(2 * r) != (float)r) ++bad2;
    }
    std::printf("PROBE256 bad8=%d bad2=%d\n", bad8, bad2);
    std::printf("sample 8r: r=0:%g/%g r=1:%g/%g r=100:%g/%g r=255:%g/%g\n",
                row.GetValue(0), row.GetValue(1), row.GetValue(8), row.GetValue(9),
                row.GetValue(800), row.GetValue(801), row.GetValue(2040), row.GetValue(2041));
    std::printf("sample 2r: r=0:%g r=1:%g r=100:%g r=255:%g\n",
                row.GetValue(0), row.GetValue(2), row.GetValue(200), row.GetValue(510));
}

int main() {
    std::vector<float> h(2 * N, 0.0f);
    for (int r = 0; r < N; ++r) { h[2 * r] = (float)r; h[2 * r + 1] = (float)r + 0.5f; }
    GM_ADDR s = (GM_ADDR)AscendC::GmAlloc(2 * N * sizeof(float));
    std::memcpy(s, h.data(), 2 * N * sizeof(float));
    ICPU_RUN_KF(probe_kernel, 1u, s);
    return 0;
}
