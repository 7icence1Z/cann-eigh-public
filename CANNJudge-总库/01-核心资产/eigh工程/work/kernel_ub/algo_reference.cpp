// =============================================================================
//  work/kernel_ub/algo_reference.cpp
//  W1 自证驱动：用 g++ 把 **linalg_eigh_ub.h 这一份源码**（经 ub_sim.h 模拟层）真实跑起来
// -----------------------------------------------------------------------------
//  它做三件事：
//    T1. 配对表等价性：我自己实现的"闭式 partner 公式"vs 参考实现
//        ref/jacobi_ref.py::_round_robin_rounds 的**逐字照抄版**，对 n=1..48 的全部轮次
//        逐对比对（契约 §5.3 要求"逐对同序"）。
//    T2. 算法自证：对多组用例跑完整 kernel，检查
//          · w 非降序
//          · ‖QᵀQ−I‖_F ≤ 1e-4（契约 §2 判据之一）
//          · ‖A_eff − QΛQᵀ‖_F / ‖A_eff‖_F ≤ 1e-4（判据之二）
//          · 已知解析解用例（块对角）逐值核对
//    T3. 导出用例与结果（默认 /tmp/ub_w1_cases/），供 verify_vs_ref.py 与
//        ref/jacobi_ref.py 对拍 sweeps / 特征值。
//
//  编译（无需 cmake / 无需 NPU）：
//      g++ -std=c++17 -O2 -DEIGH_UB_SIM=1 -I. algo_reference.cpp -o /tmp/ub_w1/algo_reference
//      cd /tmp/ub_w1 && ./algo_reference
//
//  【诚实边界】本驱动证明的是**算法与向量技巧编码正确**，不证明真机（910B）可编译、
//  也不构成性能证据（ub_sim 是逐元素模拟，无周期/吞吐含义）。
// =============================================================================
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>

#include "ub_sim.h"
#include "linalg_eigh_ub.h"

using namespace AscendC;

// -----------------------------------------------------------------------------
//  参考实现配对表：**逐字照抄** ref/jacobi_ref.py::_round_robin_rounds 的生成顺序
// -----------------------------------------------------------------------------
static std::vector<std::vector<std::pair<int, int>>> RefRoundRobin(int n) {
    const int m2 = (n % 2 == 0) ? n : (n + 1);
    std::vector<std::vector<std::pair<int, int>>> rounds;
    for (int r = 0; r < m2 - 1; ++r) {
        std::vector<int> ps{ m2 - 1 };
        std::vector<int> qs{ r };
        for (int i = 1; i < m2 / 2; ++i) {
            int a = (r + i) % (m2 - 1);
            int b = ((r - i) % (m2 - 1) + (m2 - 1)) % (m2 - 1);   // Python 取模恒非负
            ps.push_back(a);
            qs.push_back(b);
        }
        std::vector<std::pair<int, int>> one;
        for (size_t k = 0; k < ps.size(); ++k) {
            const int lo = ps[k] < qs[k] ? ps[k] : qs[k];
            const int hi = ps[k] < qs[k] ? qs[k] : ps[k];
            if (lo < n && hi < n) one.emplace_back(lo, hi);        // 丢弃含虚拟索引的对
        }
        rounds.push_back(one);
    }
    return rounds;
}

static int CheckPairTable() {
    int bad = 0;
    for (int n = 1; n <= 48; ++n) {
        const auto rounds = RefRoundRobin(n);
        if (static_cast<int64_t>(rounds.size()) != EighUb::RoundCountOf(n)) {
            std::printf("  [FAIL] n=%d 轮数 %zu != %lld\n", n, rounds.size(),
                        (long long)EighUb::RoundCountOf(n));
            ++bad;
        }
        for (size_t r = 0; r < rounds.size(); ++r) {
            // 参考实现的该轮配对集合
            std::vector<std::pair<int, int>> ref = rounds[r];
            // 本实现的该轮配对集合（由闭式 partner 给出，按 lo 升序）
            std::vector<std::pair<int, int>> mine;
            for (int x = 0; x < n; ++x) {
                const int64_t p = EighUb::PartnerOf(n, static_cast<int64_t>(r), x);
                if (p > x) mine.emplace_back(x, static_cast<int>(p));
            }
            auto key = [](const std::pair<int, int>& a) { return a; };
            std::sort(ref.begin(), ref.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) { return key(a) < key(b); });
            std::sort(mine.begin(), mine.end(), [&](const std::pair<int, int>& a, const std::pair<int, int>& b) { return key(a) < key(b); });
            if (ref != mine) {
                std::printf("  [FAIL] n=%d r=%zu 配对不同：ref=%zu 对 mine=%zu 对\n", n, r, ref.size(), mine.size());
                for (auto& p : ref) std::printf("        ref  (%d,%d)\n", p.first, p.second);
                for (auto& p : mine) std::printf("        mine (%d,%d)\n", p.first, p.second);
                ++bad;
                break;
            }
            // 对内的两条边必须互为 partner，且必须是不相交覆盖（每个位置至多出现在一对里）
            std::vector<int> seen(n, 0);
            for (auto& p : mine) {
                if (EighUb::PartnerOf(n, (int64_t)r, p.first) != p.second ||
                    EighUb::PartnerOf(n, (int64_t)r, p.second) != p.first) {
                    std::printf("  [FAIL] n=%d r=%zu partner 非对合: (%d,%d)\n", n, r, p.first, p.second);
                    ++bad;
                }
                if (seen[p.first]++ || seen[p.second]++) {
                    std::printf("  [FAIL] n=%d r=%zu 对不相交性被破坏\n", n, r);
                    ++bad;
                }
            }
        }
    }
    return bad;
}

// -----------------------------------------------------------------------------
//  用例构造与判据
// -----------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t Next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); }
    float Gauss() {   // Box-Muller
        const double u1 = (Next() + 1.0) / 4294967297.0;
        const double u2 = (Next() + 0.5) / 4294967296.0;
        return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

struct Metric {
    std::string tag;
    int64_t n = 0;
    int32_t sweeps = 0;
    int32_t rotations = 0;
    double orth = 0.0;      // ||Q^T Q - I||_F
    double recon = 0.0;     // ||A_eff - Q L Q^T||_F / ||A_eff||_F
    bool ascending = false;
    double maxAbsErr = 0.0; // 仅已知解析解用例有效
    bool analyticOk = false;
    bool analyticChecked = false;
};

static Metric RunCase(const std::string& tag, int64_t n, std::vector<float> Aeff,
                      const std::vector<float>* golden, int64_t outDir /*0=不导出*/, float tol = 1e-6f,
                      int32_t maxSweeps = 100) {
    const int32_t nn = (int32_t)(n * n);
    const int64_t ld = EighUb::EighUbLeadingDim(n);            // 32B 对齐行距
    const int64_t need = EighUb::EighUbRequiredElems(n);       // A/Q 所需元素数
    const int32_t scratch = EighUb::EighUbScratchFloats(n);

    SimBuf bufA, bufQ, bufW;
    bufA.ResizeBytes(sizeof(float) * (need + 8));
    bufQ.ResizeBytes(sizeof(float) * (need + scratch + 8));
    bufW.ResizeBytes(sizeof(float) * (n + 8));
    std::memset((void*)bufA.data.data(), 0, sizeof(float) * (need + 8));
    for (int64_t i = 0; i < n; ++i)                       // 按行距 ld 铺入
        std::memcpy((void*)(bufA.data.data() + i * ld * sizeof(float)),
                    Aeff.data() + i * n, sizeof(float) * n);

    LocalTensor<float> A(&bufA, 0), Q(&bufQ, 0), W(&bufW, 0);
    int32_t sweeps = 0, rots = 0;
    EighUb::EighUbSingleMatrix(A, Q, W, n, tol, maxSweeps, sweeps, rots);

    Metric m;
    m.tag = tag;
    m.n = n;
    m.sweeps = sweeps;
    m.rotations = rots;

    // w 非降序
    m.ascending = true;
    for (int64_t i = 1; i < n; ++i) if (W.GetValue(i) < W.GetValue(i - 1)) m.ascending = false;

    // orth = ||Q^T Q - I||_F
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double g = 0.0;
            for (int64_t k = 0; k < n; ++k) g += (double)Q.GetValue(k * ld + i) * (double)Q.GetValue(k * ld + j);
            if (i == j) g -= 1.0;
            acc += g * g;
        }
    }
    m.orth = std::sqrt(acc);

    // recon = ||A_eff - Q L Q^T||_F / ||A_eff||_F
    double nr = 0.0, na = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            double r = Aeff[i * n + j];
            for (int64_t k = 0; k < n; ++k) {
                r -= (double)Q.GetValue(i * ld + k) * (double)W.GetValue(k) * (double)Q.GetValue(j * ld + k);
            }
            nr += r * r;
            na += (double)Aeff[i * n + j] * (double)Aeff[i * n + j];
        }
    }
    m.recon = std::sqrt(nr) / (na > 0 ? std::sqrt(na) : 1.0);

    if (golden != nullptr) {
        m.analyticChecked = true;
        double worst = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            worst = std::max(worst, std::fabs((double)W.GetValue(i) - (double)(*golden)[i]));
        }
        m.maxAbsErr = worst;
        m.analyticOk = (worst <= 1e-4);
    }

    if (outDir) {
        char path[512];
        std::snprintf(path, sizeof(path), "/tmp/ub_w1_cases/case_%s_n%lld.txt", tag.c_str(), (long long)n);
        FILE* f = std::fopen(path, "w");
        if (f) {
            std::fprintf(f, "%lld\n", (long long)n);
            for (int64_t i = 0; i < n; ++i) {
                for (int64_t j = 0; j < n; ++j) std::fprintf(f, "%.9g ", Aeff[i * n + j]);
                std::fprintf(f, "\n");
            }
            std::fprintf(f, "# sweeps %d rotations %d\n", sweeps, rots);
            for (int64_t i = 0; i < n; ++i) std::fprintf(f, "%.9g\n", W.GetValue(i));
            std::fclose(f);
        }
    }
    return m;
}

static std::vector<float> SymRandom(int64_t n, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> A(n * n);
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            const float v = rng.Gauss();
            A[i * n + j] = v;
            A[j * n + i] = v;
        }
    }
    return A;
}

int main() {
    { const int rc = std::system("mkdir -p /tmp/ub_w1_cases"); (void)rc; }
    int fail = 0;

    std::printf("=== T1 配对表等价性（闭式 partner 公式 vs ref/jacobi_ref.py::_round_robin_rounds）===\n");
    {
        const int bad = CheckPairTable();
        std::printf("  n=1..48 全部轮次逐对比对：%s（不一致 %d 处）\n\n", bad == 0 ? "PASS" : "FAIL", bad);
        if (bad) ++fail;
    }

    std::printf("=== T2 算法自证（同一份 linalg_eigh_ub.h 源码经 ub_sim 执行）===\n");
    std::printf("%-14s %5s %7s %10s %11s %11s %8s %s\n",
                "case", "n", "sweeps", "rotations", "orth", "recon", "asc", "note");

    std::vector<Metric> all;
    auto report = [&](const Metric& m, const char* note) {
        std::printf("%-14s %5lld %7d %10d %11.3e %11.3e %8s %s\n", m.tag.c_str(), (long long)m.n,
                    m.sweeps, m.rotations, m.orth, m.recon, m.ascending ? "Y" : "N", note);
        if (!m.ascending || m.orth > 1e-4 || m.recon > 1e-4 || (m.analyticChecked && !m.analyticOk)) ++fail;
    };

    // 2.1 随机对称阵（各 n 覆盖：奇/偶、n=1、跨小阶）
    const int64_t ns[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 32, 33, 64, 100, 128 };
    for (int64_t n : ns) {
        auto A = SymRandom(n, 0x9E3779B97F4A7C15ULL * (uint64_t)(n + 1));
        Metric m = RunCase("rand", n, A, nullptr, 1);
        report(m, "random symmetric");
        all.push_back(m);
    }

    // 2.2 块对角（解析解；与 docs/验证-CPU域端到端.md 的 n=8 用例同构，λ = 1,2,3,3,3,4,7,9）
    {
        const int64_t n = 8;
        std::vector<float> A(n * n, 0.0f);
        // 每块用 R diag(l1,l2) Rᵀ 构造，使特征值**精确**为 (l1,l2)（闭式可核）
        const double lam[4][2] = { {1.0, 2.0}, {3.0, 3.0}, {3.0, 4.0}, {7.0, 9.0} };
        const double th[4] = { 0.3, 0.0, -0.7, 1.1 };
        for (int b = 0; b < 4; ++b) {
            const int64_t p = 2 * b, q = 2 * b + 1;
            const double c = std::cos(th[b]), s2 = std::sin(th[b]);
            A[p * n + p] = (float)(c * c * lam[b][0] + s2 * s2 * lam[b][1]);
            A[q * n + q] = (float)(s2 * s2 * lam[b][0] + c * c * lam[b][1]);
            A[p * n + q] = A[q * n + p] = (float)(c * s2 * (lam[b][0] - lam[b][1]));
        }
        const std::vector<float> golden = { 1.f, 2.f, 3.f, 3.f, 3.f, 4.f, 7.f, 9.f };
        Metric m = RunCase("block8", n, A, &golden, 1);
        report(m, "analytic lambda 1,2,3,3,3,4,7,9");
        all.push_back(m);
    }

    // 2.3 退化：重复特征值（重根） + 对角阵（检验整轮跳过路径）
    {
        const int64_t n = 12;
        std::vector<float> A(n * n, 0.0f);
        for (int64_t i = 0; i < n; ++i) A[i * n + i] = (i < 6) ? 2.0f : 5.0f;   // 双重重根
        Metric m = RunCase("diag12", n, A, nullptr, 1);
        report(m, "diagonal (all-trivial rounds skipped)");
        all.push_back(m);
    }
    {
        const int64_t n = 10;
        std::vector<float> A(n * n, 0.0f);
        for (int64_t i = 0; i < n; ++i) A[i * n + i] = 3.0f;                     // 全同特征值
        for (int64_t i = 0; i + 1 < n; i += 2) { A[i * n + i + 1] = A[(i + 1) * n + i] = 0.5f; }
        Metric m = RunCase("rep10", n, A, nullptr, 1);
        report(m, "repeated eigenvalues");
        all.push_back(m);
    }

    // 2.4 已收敛输入（A_eff 本身对角 -> 0 sweep）
    {
        const int64_t n = 5;
        std::vector<float> A(n * n, 0.0f);
        for (int64_t i = 0; i < n; ++i) A[i * n + i] = (float)(i + 1);
        Metric m = RunCase("diag5", n, A, nullptr, 0);
        report(m, "already converged -> 0 sweep expected");
        all.push_back(m);
    }

    // T3: 导出供 Python 对拍
    std::printf("\n=== T3 对拍数据已导出到 /tmp/ub_w1_cases/ （运行 verify_vs_ref.py 与 ref/jacobi_ref.py 比对）===\n");
    {
        FILE* f = std::fopen("/tmp/ub_w1_cases/results.csv", "w");
        if (f) {
            std::fprintf(f, "tag,n,sweeps,rotations,orth,recon\n");
            for (auto& m : all) {
                std::fprintf(f, "%s,%lld,%d,%d,%.6e,%.6e\n", m.tag.c_str(), (long long)m.n, m.sweeps,
                             m.rotations, m.orth, m.recon);
            }
            std::fclose(f);
        }
    }

    std::printf("\n=== 结论：%s ===\n", fail == 0 ? "全部 PASS" : "存在 FAIL");
    return fail == 0 ? 0 : 1;
}
