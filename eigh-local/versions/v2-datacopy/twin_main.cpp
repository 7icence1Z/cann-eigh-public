// CPU 域数值验证（参数化 n/batch；随机对称矩阵）
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include "tikicpulib.h"
#include "kern_fwk.h"
#include "linalg_eigh_tiling.h"

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR);

static void ReportMetrics(const std::vector<float>& Aeff, const std::vector<float>& w,
                          const std::vector<float>& V, int n, const char* tag) {
    double orth2 = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
        double dot = 0.0; for (int k = 0; k < n; ++k) dot += (double)V[i*n+k]*V[j*n+k];
        double d = dot - (i == j ? 1.0 : 0.0); orth2 += d*d;
    }
    double rec2 = 0.0, an2 = 0.0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
        double qlq = 0.0; for (int k = 0; k < n; ++k) qlq += (double)V[i*n+k]*w[k]*V[j*n+k];  // V*diag(w)*V^T (platform formula)
        double d = (double)Aeff[i*n+j] - qlq; rec2 += d*d; an2 += (double)Aeff[i*n+j]*(double)Aeff[i*n+j];
    }
    double orth = std::sqrt(orth2), rec = std::sqrt(rec2)/std::sqrt(an2);
    std::printf("[%s] orth=%.3e %s | recon=%.3e %s\n", tag, orth, orth<=1e-4?"PASS":"FAIL",
                rec, rec<=1e-4?"PASS":"FAIL");
}

int main(int argc, char** argv) {
    const uint32_t n = (argc > 1) ? (uint32_t)atoi(argv[1]) : 8;
    const uint32_t batch = (argc > 2) ? (uint32_t)atoi(argv[2]) : 1;
    const uint32_t uplo = 0;
    std::printf("[cpu_twin] n=%u batch=%u\n", n, batch);
    LinalgEighTilingData td{};
    td.length = batch*n*n; td.batch = batch; td.n = n; td.uplo = uplo;
    td.strideN = n; td.numBlocks = 1; td.maxSweeps = 100; td.tol = 1e-6f; td.reorthEps = 1e-4f;

    const size_t aElems = (size_t)batch*n*n;
    GM_ADDR aGM = (GM_ADDR)AscendC::GmAlloc(aElems*sizeof(float));
    GM_ADDR wGM = (GM_ADDR)AscendC::GmAlloc((size_t)batch*n*sizeof(float));
    GM_ADDR vGM = (GM_ADDR)AscendC::GmAlloc((size_t)batch*n*n*sizeof(float));
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(sizeof(LinalgEighTilingData));
    GM_ADDR wsGM = (GM_ADDR)AscendC::GmAlloc((size_t)2 * n * n * sizeof(float) + 256);
    std::memset(aGM,0,aElems*sizeof(float));
    std::memset(wGM,0,(size_t)batch*n*sizeof(float));
    std::memset(vGM,0,(size_t)batch*n*n*sizeof(float));
    std::memcpy(tGM,&td,sizeof(td));

    float* A = (float*)aGM;
    srand(20261010u);
    for (uint32_t b = 0; b < batch; ++b) {
        float* Ab = A + (size_t)b*n*n;
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j <= i; ++j)
                Ab[i*n+j] = ((int)(rand()%2001) - 1000) / 1000.0f;   // 下三角随机
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = i+1; j < n; ++j) Ab[i*n+j] = 1e30f;     // 污染未选中侧
    }
    std::vector<float> Aeff0(n*n, 0.f);
    for (uint32_t i = 0; i < n; ++i) for (uint32_t j = 0; j <= i; ++j) {
        Aeff0[i*n+j] = A[i*n+j]; Aeff0[j*n+i] = A[i*n+j];
    }

    std::vector<float> w(batch*n), V(batch*n*n);
    int attempts = 0;
    for (; attempts < 8; ++attempts) {
        std::memset(wGM, 0, batch*n*sizeof(float));
        std::memset(vGM, 0, batch*n*n*sizeof(float));
        ICPU_RUN_KF(linalg_eigh<float>, 1, aGM, wGM, vGM, wsGM, tGM);
        std::memcpy(w.data(), wGM, batch*n*sizeof(float));
        std::memcpy(V.data(), vGM, batch*n*n*sizeof(float));
        bool allz = true; for (float x : V) if (x != 0.f) { allz = false; break; }
        if (!allz) break;
    }
    std::printf("[cpu_twin] attempts=%d\n", attempts+1);

    for (uint32_t b = 0; b < batch && b < 2; ++b) {
        std::printf("batch %u first5 eigenvalues:", b);
        for (uint32_t i = 0; i < 5 && i < n; ++i) std::printf(" %.4f", w[b*n+i]);
        bool asc = true; for (uint32_t i = 1; i < n; ++i) if (w[b*n+i] < w[b*n+i-1]) asc = false;
        std::printf("  (ascending=%s)\n", asc?"yes":"no");
        std::vector<float> wb(w.begin()+b*n, w.begin()+b*n+n);
        std::vector<float> Vb(V.begin()+b*n*n, V.begin()+b*n*n+n*n);
        char tag[32]; std::snprintf(tag, sizeof(tag), "batch%u", b);
        ReportMetrics(Aeff0, wb, Vb, n, tag);
    }
    AscendC::GmFree((void*)aGM); AscendC::GmFree((void*)wGM);
    AscendC::GmFree((void*)vGM); AscendC::GmFree((void*)tGM);
    return 0;
}
