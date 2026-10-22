// sim_main.cpp —— CPU 域仿真入口：跑 submit kernel 的 eigh，输出 (A, w, V) 供 Python 对拍
//
// 用法： ./app <n> [batch] [uplo] [seed] [outfile]
// 输出（文本，%.17g）：
//   line1: n batch uplo seed
//   随后 batch 块，每块：
//     A_full  n*n 行（行主序，对称全矩阵）
//     w       n   行
//     V       n*n 行（列主序：V[col*n+row]）
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#include "tikicpulib.h"
#include "kern_fwk.h"
#include "linalg_eigh_tiling.h"

template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling);

namespace {

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    double next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (double)((s >> 33) & 0xFFFFFF) / 16777216.0 - 0.5;
    }
};

}  // namespace

int main(int argc, char **argv) {
    const uint32_t n     = (argc > 1) ? (uint32_t)std::atoi(argv[1]) : 25u;
    const uint32_t batch = (argc > 2) ? (uint32_t)std::atoi(argv[2]) : 1u;
    const uint32_t uplo  = (argc > 3) ? (uint32_t)std::atoi(argv[3]) : 0u;
    const uint64_t seed  = (argc > 4) ? std::strtoull(argv[4], nullptr, 10) : 12345ull;
    const char *outPath  = (argc > 5) ? argv[5] : "sim_out.txt";

    LinalgEighTilingData td{};
    td.length     = batch * n * n;
    td.n          = n;
    td.batch      = batch;
    td.uplo       = uplo;
    td.strideN    = n;
    td.numBlocks  = 1u;
    td.maxSweeps  = 400u;
    td.tol        = 1e-7f;
    td.reorthEps  = 1e-4f;

    const size_t aElems = (size_t)batch * n * n;
    std::vector<float>  aHost(aElems, 0.0f);
    std::vector<std::vector<double>> aFull((size_t)batch, std::vector<double>((size_t)n * n, 0.0));

    for (uint32_t b = 0; b < batch; ++b) {
        Lcg rng(seed + 0x1000ull * b);
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j <= i; ++j) {
                const double v = rng.next();
                aFull[b][(size_t)i * n + j] = v;
                aFull[b][(size_t)j * n + i] = v;
            }
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j < n; ++j) {
                const bool sel = (uplo == 0u) ? (i >= j) : (i <= j);
                aHost[(size_t)b * n * n + (size_t)i * n + j] =
                    sel ? (float)aFull[b][(size_t)i * n + j] : 1e30f;   // 未选中侧污染值
            }
    }

    GM_ADDR aGM  = (GM_ADDR)AscendC::GmAlloc(aElems * sizeof(float));
    GM_ADDR wGM  = (GM_ADDR)AscendC::GmAlloc((size_t)batch * n * sizeof(float));
    GM_ADDR vGM  = (GM_ADDR)AscendC::GmAlloc(aElems * sizeof(float));
    GM_ADDR tGM  = (GM_ADDR)AscendC::GmAlloc(sizeof(LinalgEighTilingData));
    GM_ADDR wsGM = (GM_ADDR)AscendC::GmAlloc(64u * 1024u * 1024u);
    std::memcpy(aGM, aHost.data(), aElems * sizeof(float));
    std::memcpy(tGM, &td, sizeof(td));
    std::memset(wsGM, 0, 64u * 1024u * 1024u);
    std::memset(wGM, 0, (size_t)batch * n * sizeof(float));
    std::memset(vGM, 0, aElems * sizeof(float));

    ICPU_RUN_KF(linalg_eigh<float>, 1u, aGM, wGM, vGM, wsGM, tGM);

    std::vector<float> w((size_t)batch * n), V(aElems);
    std::memcpy(w.data(), wGM, (size_t)batch * n * sizeof(float));
    std::memcpy(V.data(), vGM, aElems * sizeof(float));

    FILE *f = std::fopen(outPath, "w");
    if (!f) { std::printf("[sim] cannot open %s\n", outPath); return 1; }
    std::fprintf(f, "%u %u %u %llu\n", n, batch, uplo, (unsigned long long)seed);
    for (uint32_t b = 0; b < batch; ++b) {
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j < n; ++j)
                std::fprintf(f, "%.17g\n", aFull[b][(size_t)i * n + j]);
        for (uint32_t i = 0; i < n; ++i)
            std::fprintf(f, "%.9g\n", (double)w[(size_t)b * n + i]);
        for (uint32_t k = 0; k < n * n; ++k)
            std::fprintf(f, "%.9g\n", (double)V[(size_t)b * n * n + k]);
    }
    std::fclose(f);
    std::printf("[sim] n=%u batch=%u uplo=%u seed=%llu -> %s\n", n, batch, uplo,
                (unsigned long long)seed, outPath);
    return 0;
}
