// probe_dcpad.cpp —— 验证 DataCopyPad 多块 stride 语义（GM->UB 列搬入 / UB->GM 列写出）
#include <cstdio>
#include <cstring>
#include <vector>
#include "kernel_operator.h"
#include "tikicpulib.h"
#include "kern_fwk.h"

using namespace AscendC;

static constexpr int N = 6;   // 6x6 two-float 矩阵，模拟 ZB

__global__ __aicore__ void probe_kernel(GM_ADDR srcG, GM_ADDR dstG) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> t1, t2;
    pipe.InitBuffer(t1, N * 8 * sizeof(float));
    pipe.InitBuffer(t2, N * 8 * sizeof(float));
    LocalTensor<float> col = t1.Get<float>();
    LocalTensor<float> out = t2.Get<float>();

    const int C = 1;
    // 搬入 ZB 第 C 列：元素[r][C] 位于 float 偏移 2*(r*N+C)，相邻 r 间隔 2N floats = 8N bytes
    GlobalTensor<float> srcCol;
    srcCol.SetGlobalBuffer((__gm__ float*)srcG + 2 * C, (uint32_t)(2 * N));
    DataCopyExtParams cpIn((uint16_t)N, (uint32_t)8, (uint32_t)(8 * (N - 1)), (uint32_t)0, (uint32_t)0);
    DataCopyPadExtParams<float> pad(false, 0, 0, 0.0f);
    DataCopyPad(col, srcCol, cpIn, pad);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    std::printf("tCol dump (idx:val): ");
    for (int i = 0; i < N * 8; ++i) std::printf("%d:%g ", i, col.GetValue(i));
    std::printf("\n");
    for (int r = 0; r < N; ++r) out.SetValue(8 * r, col.GetValue(8 * r));  // hi at block offset 32B
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);

    GlobalTensor<float> dstCol;
    dstCol.SetGlobalBuffer((__gm__ float*)dstG + 2 * C, (uint32_t)N);
    DataCopyExtParams cpOut((uint16_t)N, (uint32_t)4, (uint32_t)0, (uint32_t)(8 * N - 4), (uint32_t)0);
    DataCopyPad(dstCol, out, cpOut);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

int main() {
    std::vector<float> h(2 * N * N, -1.0f);
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < N; ++c) {
            h[2 * (r * N + c)] = 100.0f * r + c;         // hi
            h[2 * (r * N + c) + 1] = 100.0f * r + c + 0.5f;  // lo
        }
    GM_ADDR s = (GM_ADDR)AscendC::GmAlloc(2 * N * N * sizeof(float));
    GM_ADDR d = (GM_ADDR)AscendC::GmAlloc(2 * N * N * sizeof(float));
    std::memcpy(s, h.data(), 2 * N * N * sizeof(float));
    std::vector<float> dz(2 * N * N, -9.0f);
    std::memcpy(d, dz.data(), 2 * N * N * sizeof(float));

    ICPU_RUN_KF(probe_kernel, 1u, s, d);

    std::vector<float> out(2 * N * N);
    std::memcpy(out.data(), d, 2 * N * N * sizeof(float));
    std::printf("expected col %d hi values: ", 1);
    for (int r = 0; r < N; ++r) std::printf("%g ", 100.0f * r + 1);
    std::printf("\nactual dst col %d at float offset 2*(r*N+%d): ", 1, 1);
    for (int r = 0; r < N; ++r) std::printf("%g ", out[2 * (r * N + 1)]);
    std::printf("\nother offsets check (should stay -9):\n");
    for (int r = 0; r < N; ++r) {
        std::printf("  row %d: ", r);
        for (int c = 0; c < N; ++c) std::printf("%.0f/%.0f ", out[2 * (r * N + c)], out[2 * (r * N + c) + 1]);
        std::printf("\n");
    }
    return 0;
}
