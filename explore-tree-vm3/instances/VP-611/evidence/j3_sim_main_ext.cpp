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
#include <algorithm>
#include <string>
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

// —— 追加的 A 分布（SIM_A_DIST 切换；默认 "lcg" 保持原有行为）——

// 环境变量读取（用于分布参数化）
double EnvF(const char *k, double d) {
    const char *v = std::getenv(k);
    return v ? std::atof(v) : d;
}

// i.i.d. 标准正态（Box-Muller，从同一 Lcg 派生）
double Gauss(Lcg &rng) {
    double u1 = rng.next() + 0.5;             // (-0.5,0.5)+0.5 -> [0,1)
    double u2 = rng.next() + 0.5;
    if (u1 <= 1e-12) u1 = 1e-12;
    const double TWO_PI = 6.28318530717958647692;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(TWO_PI * u2);
}

// 随机正交基 Q（列）：高斯矩阵 -> Gram-Schmidt
void GramSchmidtQ(uint32_t n, Lcg &rng, std::vector<double> &Q) {
    Q.assign((size_t)n * n, 0.0);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = Gauss(rng);
    for (uint32_t j = 0; j < n; ++j) {
        for (uint32_t k = 0; k < j; ++k) {
            double dot = 0.0;
            for (uint32_t i = 0; i < n; ++i) dot += Q[(size_t)i * n + k] * Q[(size_t)i * n + j];
            for (uint32_t i = 0; i < n; ++i) Q[(size_t)i * n + j] -= dot * Q[(size_t)i * n + k];
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < n; ++i) nrm += Q[(size_t)i * n + j] * Q[(size_t)i * n + j];
        nrm = std::sqrt(nrm > 0.0 ? nrm : 1.0);
        for (uint32_t i = 0; i < n; ++i) Q[(size_t)i * n + j] /= nrm;
    }
}

// A = Q diag(lam) Qᵀ（对称；i<=>j 浮点精确相等）
void AssembleFromSpec(uint32_t n, const std::vector<double> &Q, const std::vector<double> &lam,
                      std::vector<double> &A) {
    A.assign((size_t)n * n, 0.0);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < n; ++j) {
            double s = 0.0;
            for (uint32_t k = 0; k < n; ++k) s += Q[(size_t)i * n + k] * lam[k] * Q[(size_t)j * n + k];
            A[(size_t)i * n + j] = s;
        }
}

// randn：M iid N(0,1) -> A=(M+Mᵀ)/2
void MakeRandn(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> M((size_t)n * n, 0.0);
    for (size_t i = 0; i < M.size(); ++i) M[i] = Gauss(rng);
    A.assign((size_t)n * n, 0.0);
    for (uint32_t i = 0; i < n; ++i)
        for (uint32_t j = 0; j < n; ++j)
            A[(size_t)i * n + j] = 0.5 * (M[(size_t)i * n + j] + M[(size_t)j * n + i]);
}

// widespec：λ = linspace(-1e3,1e3,n) + N(0,1) 扰动（小相对扰动，谱宽大）
void MakeWideSpec(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> Q, lam(n, 0.0);
    GramSchmidtQ(n, rng, Q);
    for (uint32_t i = 0; i < n; ++i) {
        const double t = (n > 1u) ? (double)i / (double)(n - 1u) : 0.5;
        lam[i] = -1000.0 + 2000.0 * t + Gauss(rng) * 1.0;
    }
    std::sort(lam.begin(), lam.end());
    AssembleFromSpec(n, Q, lam, A);
}

// nearmerge：每 G 个一组近简并（组内差 = SIM_NM_GAP），组间跨度 = 2*SIM_NM_RANGE
void MakeNearMerge(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> Q, lam(n, 0.0);
    GramSchmidtQ(n, rng, Q);
    uint32_t grp = (uint32_t)std::max(1.0, EnvF("SIM_NM_GROUP", 8.0));
    const double gap   = EnvF("SIM_NM_GAP", 1e-7);
    const double range = EnvF("SIM_NM_RANGE", 10.0);
    const uint32_t G = (n + grp - 1u) / grp;      // 组数
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t g = i / grp;
        const uint32_t k = i % grp;
        const double ct = (G > 1u) ? (double)g / (double)(G - 1u) : 0.5;
        const double center = -range + 2.0 * range * ct;
        lam[i] = center + (double)k * gap;
    }
    AssembleFromSpec(n, Q, lam, A);
}

// pairs：大部分 λ 良好分离，仅随机选 SIM_PAIR_N 对相邻 λ 拉近到 SIM_PAIR_GAP
void MakePairs(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> Q, lam(n, 0.0);
    GramSchmidtQ(n, rng, Q);
    const double range = EnvF("SIM_PAIR_RANGE", 10.0);
    for (uint32_t i = 0; i < n; ++i) {
        const double t = (n > 1u) ? (double)i / (double)(n - 1u) : 0.5;
        lam[i] = -range + 2.0 * range * t + Gauss(rng) * (range * 1e-3);
    }
    std::sort(lam.begin(), lam.end());
    const int npair = (int)EnvF("SIM_PAIR_N", 4.0);
    const double pgap = EnvF("SIM_PAIR_GAP", 1e-3);
    for (int p = 0; p < npair && n >= 2u; ++p) {
        uint32_t idx = (uint32_t)((rng.next() + 0.5) * (double)(n - 1u));
        if (idx >= n - 1u) idx = n - 2u;
        lam[idx + 1u] = lam[idx] + pgap;           // 与左邻拉近
    }
    std::sort(lam.begin(), lam.end());
    AssembleFromSpec(n, Q, lam, A);
}

// [VP-611] diagwide：λ = logspace(-6, 6, n)（大动态范围对角，任务书指定）；A = Q diag(λ) Qᵀ
void MakeDiagWide(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> Q, lam(n, 0.0);
    GramSchmidtQ(n, rng, Q);
    const double lo = EnvF("SIM_DW_LO", -6.0), hi = EnvF("SIM_DW_HI", 6.0);
    for (uint32_t i = 0; i < n; ++i) {
        const double t = (n > 1u) ? (double)i / (double)(n - 1u) : 0.5;
        lam[i] = std::pow(10.0, lo + (hi - lo) * t);
    }
    AssembleFromSpec(n, Q, lam, A);
}

// [VP-611] uniscale：整矩阵量级 = SIM_U_SCALE（用于真正触发 ISCALE=1/2）；λ = s*linspace(-1,1)+噪声
void MakeUniScale(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> Q, lam(n, 0.0);
    GramSchmidtQ(n, rng, Q);
    const double s = EnvF("SIM_U_SCALE", 1.0);
    for (uint32_t i = 0; i < n; ++i) {
        const double t = (n > 1u) ? (double)i / (double)(n - 1u) : 0.5;
        lam[i] = s * (-1.0 + 2.0 * t + Gauss(rng) * 1e-3);
    }
    std::sort(lam.begin(), lam.end());
    AssembleFromSpec(n, Q, lam, A);
}

// clustered：3 个不同值各占 n/3；幅度由 SIM_CL_SCALE 控制
void MakeClustered(uint32_t n, Lcg &rng, std::vector<double> &A) {
    std::vector<double> Q, lam(n, 0.0);
    GramSchmidtQ(n, rng, Q);
    const double scale = EnvF("SIM_CL_SCALE", 1.0);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t c = (uint32_t)((double)i * 3.0 / (double)n);
        if (c > 2u) c = 2u;
        lam[i] = scale * ((c == 0u) ? -1.0 : (c == 1u ? 0.0 : 1.0));
    }
    AssembleFromSpec(n, Q, lam, A);
}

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

    const char *distEnv = std::getenv("SIM_A_DIST");
    const std::string dist = distEnv ? std::string(distEnv) : std::string("lcg");
    std::printf("[sim] SIM_A_DIST=%s\n", dist.c_str());

    for (uint32_t b = 0; b < batch; ++b) {
        Lcg rng(seed + 0x1000ull * b);
        std::vector<double> &AB = aFull[(size_t)b];
        if (dist == "randn") {
            MakeRandn(n, rng, AB);
        } else if (dist == "widespec") {
            MakeWideSpec(n, rng, AB);
        } else if (dist == "nearmerge") {
            MakeNearMerge(n, rng, AB);
        } else if (dist == "pairs") {
            MakePairs(n, rng, AB);
        } else if (dist == "clustered") {
            MakeClustered(n, rng, AB);
        } else if (dist == "diagwide") {
            MakeDiagWide(n, rng, AB);
        } else if (dist == "uniscale") {
            MakeUniScale(n, rng, AB);
        } else {  // 默认 "lcg"：保持原有自造 LCG 行为不变
            for (uint32_t i = 0; i < n; ++i)
                for (uint32_t j = 0; j <= i; ++j) {
                    const double v = rng.next();
                    AB[(size_t)i * n + j] = v;
                    AB[(size_t)j * n + i] = v;
                }
        }
        for (uint32_t i = 0; i < n; ++i)
            for (uint32_t j = 0; j < n; ++j) {
                const bool sel = (uplo == 0u) ? (i >= j) : (i <= j);
                aHost[(size_t)b * n * n + (size_t)i * n + j] =
                    sel ? (float)AB[(size_t)i * n + j] : 1e30f;   // 未选中侧污染值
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
