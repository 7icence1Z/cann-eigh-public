
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include "kernel_operator.h"

static const int HS_NL = 7400;
long long HsLineGmR[HS_NL];
long long HsLineGmW[HS_NL];
long long HsLineUbR[HS_NL];
long long HsLineUbW[HS_NL];
static long long HsGmR = 0, HsGmW = 0, HsUbR = 0, HsUbW = 0;

extern "C" long long HsTfCall(int line, int isGm, int isSet) {
    if (line < 0 || line >= HS_NL) return 0;
    if (isGm) { if (isSet) { HsLineGmW[line]++; HsGmW++; } else { HsLineGmR[line]++; HsGmR++; } }
    else      { if (isSet) { HsLineUbW[line]++; HsUbW++; } else { HsLineUbR[line]++; HsUbR++; } }
    return 0;
}

#include "D:/cann2026/ref/research/_gmrun1/k/linalg_eigh.cpp"

int main(int argc, char** argv) {
    const int64_t n = std::atoll(argv[1]);
    const int uplo = (argc > 2) ? std::atoi(argv[2]) : 0;
    const size_t nA = (size_t)(n * n);
    std::vector<float> A(nA, 0.0f), W((size_t)n, 0.0f), V(nA, 0.0f);
    unsigned long long s = 12345u;
    for (size_t i = 0; i < nA; ++i) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        A[i] = (float)((double)((s >> 11) % 2000) / 1000.0 - 1.0);
    }
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = i + 1; j < n; ++j) {
            const float v = 0.5f * (A[i * n + j] + A[j * n + i]);
            A[i * n + j] = v; A[j * n + i] = v;
        }
    const size_t wsPerBatch = (size_t)EighGmSliceFloats(n);
    std::vector<float> ws((size_t)((16LL * 1024 * 1024) / 4) + wsPerBatch + 8192, 0.0f);
    LinalgEighTilingData td{};
    td.length = (uint32_t)(n * n); td.batch = 1; td.n = (uint32_t)n;
    td.uplo = (uint32_t)uplo; td.strideN = (uint32_t)n; td.numBlocks = 1;
    td.maxSweeps = 400; td.tol = 1e-7f; td.reorthEps = 1e-4f;
    AscendC::UbReset(); AscendC::McSetBlocks(1); AscendC::McSetThreadCtx(0, 1);
    linalg_eigh<float>((GM_ADDR)A.data(), (GM_ADDR)W.data(), (GM_ADDR)V.data(),
                       (GM_ADDR)ws.data(), (GM_ADDR)&td);
    std::printf("SUM gm_r=%lld gm_w=%lld ub_r=%lld ub_w=%lld\n", HsGmR, HsGmW, HsUbR, HsUbW);
    for (int i = 1; i < HS_NL; ++i) {
        if (HsLineGmR[i] || HsLineGmW[i] || HsLineUbR[i] || HsLineUbW[i])
            std::printf("LINE %d %lld %lld %lld %lld\n", i,
                        HsLineGmR[i], HsLineGmW[i], HsLineUbR[i], HsLineUbW[i]);
    }
    return 0;
}
