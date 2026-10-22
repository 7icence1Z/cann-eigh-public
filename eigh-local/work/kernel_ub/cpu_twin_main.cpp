// =============================================================================
//  work/kernel_ub/cpu_twin_main.cpp —— CPU 域孪生 host 入口
//  运行 kernel（真实 tikicpulib 执行，含 vgather），回读并做判分口径复算：
//    · λ 非降序 + 与解析解对照
//    · ||QᵀQ − I||_F ≤ 1e-4
//    · ||A_eff − QΛQᵀ||_F / ||A_eff||_F ≤ 1e-4
//  说明：本项目已知 tikicpulib 有 GM 回读抖动（约 1/4 全零），故重试并**如实打印尝试次数**。
// =============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <ctime>

#include "tikicpulib.h"
#include "kern_fwk.h"
#include "linalg_eigh_ub.h"

extern "C" __global__ __aicore__ void eigh_ub_cpu_twin(GM_ADDR Agm, GM_ADDR wgm, GM_ADDR Vgm,
                                                       GM_ADDR workspace, GM_ADDR tiling);
struct CpuTwinCtrl {
    int32_t n; int32_t maxSweeps; float tol; int32_t sweeps; int32_t rotations;
};

struct Rng { uint64_t s; explicit Rng(uint64_t x) : s(x ? x : 1) {}
    uint32_t N() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); }
    float G() { const double u1 = (N() + 1.0) / 4294967297.0, u2 = (N() + 0.5) / 4294967296.0;
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2)); } };

static int RunOne(int64_t n, const std::vector<float>& A, const std::vector<float>* golden,
                  const char* tag);

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int fail = 0;
    // (a) 解析解用例：4 个 2x2 块，λ 精确为 1,2,3,3,3,4,7,9（与 docs/验证-CPU域端到端.md 同构）
    {
        const int64_t n = 8;
        const int32_t nn = (int32_t)(n * n);
        std::vector<float> A(nn, 0.0f);
        const double lam[4][2] = { {1,2}, {3,3}, {3,4}, {7,9} };
        const double th[4] = { 0.3, 0.0, -0.7, 1.1 };
        for (int b = 0; b < 4; ++b) {
            const int64_t p = 2 * b, q = 2 * b + 1;
            const double c = std::cos(th[b]), s = std::sin(th[b]);
            A[p * n + p] = (float)(c * c * lam[b][0] + s * s * lam[b][1]);
            A[q * n + q] = (float)(s * s * lam[b][0] + c * c * lam[b][1]);
            A[p * n + q] = A[q * n + p] = (float)(c * s * (lam[b][0] - lam[b][1]));
        }
        const std::vector<float> golden = { 1.f, 2.f, 3.f, 3.f, 3.f, 4.f, 7.f, 9.f };
        fail |= RunOne(n, A, &golden, "block8-analytic");
    }
    // (b) 随机对称阵：判据 = 非降序 + orth + recon（recon 通过即隐含 λ 正确）
    for (int64_t n : { (int64_t)17, (int64_t)20, (int64_t)32 }) {   // 含非 8 倍数 n（行距 ld>n 的填充路径）   // 含 17/20（n 非 8 倍数 -> 行距 ld>n 的填充路径）
        const int32_t nn = (int32_t)(n * n);
        std::vector<float> A(nn);
        Rng rng(0x9E3779B97F4A7C15ULL * (uint64_t)(n + 1));
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j <= i; ++j) { const float v = rng.G(); A[i * n + j] = v; A[j * n + i] = v; }
        char tag[64];
        std::snprintf(tag, sizeof(tag), "rand-n%lld", (long long)n);
        fail |= RunOne(n, A, nullptr, tag);
    }
    std::printf("\n[cpu_twin] OVERALL: %s\n", fail == 0 ? "ALL PASS" : "FAIL");
    return fail;
}

static int RunOne(int64_t n, const std::vector<float>& A, const std::vector<float>* golden,
                  const char* tag) {
    (void)tag;
    {
    const int32_t nn = (int32_t)(n * n);

    const int64_t ld = EighUb::EighUbLeadingDim(n);
    const int64_t need = EighUb::EighUbRequiredElems(n);
    GM_ADDR Agm = (GM_ADDR)AscendC::GmAlloc((need + 8) * sizeof(float));   // 行距 ld 的填充布局
    GM_ADDR wgm = (GM_ADDR)AscendC::GmAlloc((ld + 8) * sizeof(float));   // count=ld 对齐余量
    GM_ADDR Vgm = (GM_ADDR)AscendC::GmAlloc(nn * sizeof(float));
    GM_ADDR ws  = (GM_ADDR)AscendC::GmAlloc(1024);
    GM_ADDR ctl = (GM_ADDR)AscendC::GmAlloc(4096);
    std::memset((void*)Agm, 0, (need + 8) * sizeof(float));
    for (int64_t i = 0; i < n; ++i)                        // 按行距 ld 铺入 A_eff
        std::memcpy((void*)((float*)Agm + i * ld), A.data() + i * n, n * sizeof(float));

    int attempt = 0;
    std::vector<float> w(n, 0.f), V(nn, 0.f);
    for (; attempt < 3; ++attempt) {
        std::memset((void*)wgm, 0, n * sizeof(float));
        std::memset((void*)Vgm, 0, nn * sizeof(float));
        CpuTwinCtrl* c = (CpuTwinCtrl*)ctl;
        c->n = (int32_t)n; c->maxSweeps = 100; c->tol = 1e-6f; c->sweeps = 0; c->rotations = 0;
        ICPU_RUN_KF(eigh_ub_cpu_twin, 1, Agm, wgm, Vgm, ws, ctl);
        std::memcpy(w.data(), (void*)wgm, n * sizeof(float));
        std::memcpy(V.data(), (void*)Vgm, nn * sizeof(float));
        bool nonzero = false;
        for (int i = 0; i < n; ++i) if (w[i] != 0.0f) nonzero = true;
        if (nonzero) break;                       // tikicpulib GM 回读抖动 -> 重试
    }
    const CpuTwinCtrl* c = (const CpuTwinCtrl*)ctl;
    std::printf("--- case %-16s n=%-4lld attempts=%d sweeps=%d rotations=%d\n", tag, (long long)n,
                attempt + 1, c->sweeps, c->rotations);
    int fail = 0;
    bool asc = true;
    for (int i = 1; i < n; ++i) if (w[i] < w[i - 1]) asc = false;
    std::printf("[host] non-descending: %s", asc ? "PASS" : "FAIL");
    if (!asc) fail = 1;
    if (golden) {
        double emax = 0.0;
        for (int i = 0; i < n; ++i) emax = std::max(emax, std::fabs((double)w[i] - (*golden)[i]));
        std::printf(" ; lambda max|err| vs analytic = %.3e %s", emax, emax <= 1e-4 ? "PASS" : "FAIL");
        if (emax > 1e-4) fail = 1;
    }
    std::printf("\n");
    std::printf("       w[0..2]= %.6f %.6f %.6f  |  sweeps=%d rotations=%d (pair slots=%d)\n",
                (double)w[0], n > 1 ? (double)w[1] : 0.0, n > 2 ? (double)w[2] : 0.0,
                c->sweeps, c->rotations, c->sweeps * (int)(n * (n - 1) / 2));

    // V 是"按列存"：V[j*n+k] = Q[k][j] -> Q[i][j] = V[j*n+i]
    auto Q = [&](int64_t i, int64_t j) { return (double)V[j * n + i]; };
    double o = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double g = 0.0;
            for (int64_t k = 0; k < n; ++k) g += Q(k, i) * Q(k, j);
            if (i == j) g -= 1.0;
            o += g * g;
        }
    }
    o = std::sqrt(o);
    double nr = 0.0, na = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double r = A[i * n + j];
            for (int64_t k = 0; k < n; ++k) r -= Q(i, k) * w[k] * Q(j, k);
            nr += r * r;
            na += (double)A[i * n + j] * A[i * n + j];
        }
    }
    const double rec = std::sqrt(nr) / std::sqrt(na);
    std::printf("       ||Q^T Q - I||_F = %.3e %s ; recon = %.3e %s\n", o, o <= 1e-4 ? "PASS" : "FAIL",
                rec, rec <= 1e-4 ? "PASS" : "FAIL");
    if (o > 1e-4 || rec > 1e-4) fail = 1;
    return fail;
    }
}
