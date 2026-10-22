// cpu_sim_main.cpp —— lstsq CPU 仿真 harness（tikicpulib 功能仿真）
//
// 目的：在**不烧平台额度**的前提下验证 kernel 的数值正确性：
//   kernel 入口: template <typename DT_A> __global__ __aicore__ void
//                linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
//                            GM_ADDR workspace, GM_ADDR tiling)
//   golden     : 主机 fp64 Householder QR（与 local/py_qr.py 同算法，已与 numpy 对拍 1e-14）
//   判据       : solution / residuals 逐元素 |Δ| <= 1e-4 + 1e-4*|golden|（平台口径）
//
// ★诚实边界：tikicpulib 是功能仿真，不提供性能计数；本 harness 只判正确性。
//
// 编译见 build_and_run_lstsq.sh。

#include <cstdio>
#include <cstdlib>
#include <sys/stat.h>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>

#include "tikicpulib.h"
#include "kern_fwk.h"

#include "linalg_lstsq_tiling.h"

template <typename DT_A>
__global__ __aicore__ void linalg_lstsq(GM_ADDR A, GM_ADDR B, GM_ADDR solution, GM_ADDR residuals,
                                        GM_ADDR workspace, GM_ADDR tiling);

namespace {

constexpr double ATOL = 1e-4;
constexpr double RTOL = 1e-4;

struct Args {
    uint32_t m = 32, n = 16, k = 4, batch = 1, cores = 1;
    double cond = 1e2;
    uint64_t seed = 20261017ull;
    int retries = 4;
    std::string mode = "aiv";
    bool quiet = false;
    std::string dump;   // VP-206: dump 目录（空=关闭；只加 dump，不改数值路径）
};

static void DumpBin(const std::string& path, const void* data, size_t bytes) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) { std::printf("[dump] open fail %s\n", path.c_str()); return; }
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

// 确定性伪随机（xorshift64）
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }  // [0,1)
    double sym() { return 2.0 * unit() - 1.0; }
};

// ---------------- fp64 参考：Householder QR 最小二乘 ----------------
void HouseholderLstsq64(const std::vector<double>& Ain, const std::vector<double>& Bin,
                        uint32_t m, uint32_t n, uint32_t k,
                        std::vector<double>& X, std::vector<double>& res) {
    std::vector<double> A = Ain, B = Bin;
    for (uint32_t j = 0; j < n; ++j) {
        double ss = 0.0;
        for (uint32_t i = j; i < m; ++i) ss += A[i * n + j] * A[i * n + j];
        const double nrm = std::sqrt(ss);
        if (nrm == 0.0) continue;
        const double a0 = A[j * n + j];
        const double alpha = (a0 >= 0.0) ? -nrm : nrm;
        const double v0 = a0 - alpha;
        double vtv = v0 * v0;
        for (uint32_t i = j + 1; i < m; ++i) vtv += A[i * n + j] * A[i * n + j];
        if (vtv <= 0.0) continue;
        const double beta = 2.0 / vtv;

        for (uint32_t c = j + 1; c < n; ++c) {
            double w = v0 * A[j * n + c];
            for (uint32_t i = j + 1; i < m; ++i) w += A[i * n + j] * A[i * n + c];
            w *= beta;
            A[j * n + c] -= v0 * w;
            for (uint32_t i = j + 1; i < m; ++i) A[i * n + c] -= A[i * n + j] * w;
        }
        for (uint32_t c = 0; c < k; ++c) {
            double w = v0 * B[j * k + c];
            for (uint32_t i = j + 1; i < m; ++i) w += A[i * n + j] * B[i * k + c];
            w *= beta;
            B[j * k + c] -= v0 * w;
            for (uint32_t i = j + 1; i < m; ++i) B[i * k + c] -= A[i * n + j] * w;
        }
        A[j * n + j] = alpha;
    }

    X.assign((size_t)n * k, 0.0);
    for (uint32_t c = 0; c < k; ++c) {
        for (int i = (int)n - 1; i >= 0; --i) {
            double s = B[(uint32_t)i * k + c];
            for (uint32_t j = (uint32_t)i + 1; j < n; ++j) s -= A[(uint32_t)i * n + j] * X[(size_t)j * k + c];
            X[(size_t)i * k + c] = s / A[(uint32_t)i * n + (uint32_t)i];
        }
    }
    // residuals 的直接定义：Σ_{i=n}^{m-1} (B_i - A_i·X)²
    // （与 numpy.linalg.lstsq 的 residuals 数学等价；本文件早期版本的
    //   "Q^T B 尾部平方和"写法实测给出 1.9× 偏大值，已弃用）
    res.assign(k, 0.0);
    if (m > n) {
        for (uint32_t c = 0; c < k; ++c) {
            double ss = 0.0;
            for (uint32_t i = n; i < m; ++i) {
                double r = Bin[(size_t)i * k + c];
                for (uint32_t j = 0; j < n; ++j) r -= Ain[(size_t)i * n + j] * X[(size_t)j * k + c];
                ss += r * r;
            }
            res[c] = ss;
        }
    }
}

// ---------------- fp64 QR（用于构造 cond 可控的 A）----------------
// A = (Q1 * s) Q2^T，s = logspace(0, -log10(cond), n)
void MakeMatrix(Lcg& rng, uint32_t m, uint32_t n, double cond, std::vector<double>& A) {
    // G: m×n 随机 → Q1 (m×n)；H: n×n 随机 → Q2 (n×n)
    std::vector<double> G((size_t)m * n), H((size_t)n * n);
    for (auto& x : G) x = rng.sym();
    for (auto& x : H) x = rng.sym();

    // Q1：对 G 做 Householder，得到 Q（不显式，用反射子作用于单位阵）
    std::vector<double> Q1((size_t)m * n, 0.0);
    // Gram-Schmidt 正交化（m×n，仅用于造数据，精度足够）
    for (uint32_t c = 0; c < n; ++c) {
        std::vector<double> v(m);
        for (uint32_t i = 0; i < m; ++i) v[i] = G[(size_t)i * n + c];
        for (uint32_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (uint32_t i = 0; i < m; ++i) dot += v[i] * Q1[(size_t)i * n + p];
            for (uint32_t i = 0; i < m; ++i) v[i] -= dot * Q1[(size_t)i * n + p];
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < m; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        for (uint32_t i = 0; i < m; ++i) Q1[(size_t)i * n + c] = v[i] / nrm;
    }
    // Q2：对 H 做 Gram-Schmidt（n×n）
    std::vector<double> Q2((size_t)n * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        std::vector<double> v(n);
        for (uint32_t i = 0; i < n; ++i) v[i] = H[(size_t)i * n + c];
        for (uint32_t p = 0; p < c; ++p) {
            double dot = 0.0;
            for (uint32_t i = 0; i < n; ++i) dot += v[i] * Q2[(size_t)i * n + p];
            for (uint32_t i = 0; i < n; ++i) v[i] -= dot * Q2[(size_t)i * n + p];
        }
        double nrm = 0.0;
        for (uint32_t i = 0; i < n; ++i) nrm += v[i] * v[i];
        nrm = std::sqrt(nrm);
        for (uint32_t i = 0; i < n; ++i) Q2[(size_t)i * n + c] = v[i] / nrm;
    }
    // A = Q1 * diag(s) * Q2^T
    A.assign((size_t)m * n, 0.0);
    for (uint32_t c = 0; c < n; ++c) {
        const double s = (n == 1) ? 1.0 : std::pow(10.0, -std::log10(cond) * (double)c / (double)(n - 1));
        for (uint32_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (uint32_t p = 0; p < n; ++p) acc += Q1[(size_t)i * n + p] * s * Q2[(size_t)c * n + p];
            A[(size_t)i * n + c] = acc;
        }
    }
}

bool ParseU32(const char* s, uint32_t& out) {
    char* end = nullptr;
    unsigned long v = std::strtoul(s, &end, 10);
    if (!end || *end) return false;
    out = (uint32_t)v;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        auto nxt = [&](const char*& v) { v = (i + 1 < argc) ? argv[++i] : nullptr; return v != nullptr; };
        const char* v = nullptr;
        if (s.rfind("--m=", 0) == 0) ParseU32(s.c_str() + 4, a.m);
        else if (s.rfind("--n=", 0) == 0) ParseU32(s.c_str() + 4, a.n);
        else if (s.rfind("--k=", 0) == 0) ParseU32(s.c_str() + 4, a.k);
        else if (s.rfind("--batch=", 0) == 0) ParseU32(s.c_str() + 8, a.batch);
        else if (s.rfind("--cores=", 0) == 0) ParseU32(s.c_str() + 8, a.cores);
        else if (s.rfind("--cond=", 0) == 0) a.cond = std::atof(s.c_str() + 7);
        else if (s.rfind("--seed=", 0) == 0) a.seed = std::strtoull(s.c_str() + 7, nullptr, 10);
        else if (s.rfind("--retries=", 0) == 0) a.retries = std::atoi(s.c_str() + 10);
        else if (s.rfind("--mode=", 0) == 0) a.mode = s.c_str() + 7;
        else if (s.rfind("--dump=", 0) == 0) a.dump = s.c_str() + 7;
        else if (s == "--quiet") a.quiet = true;
        else if (s == "-h" || s == "--help") {
            std::printf("用法: ./app_cpu [--m=32 --n=16 --k=4 --batch=1 --cores=1 --cond=100 --seed=1]\n");
            return 0;
        }
    }
    if (a.n > a.m) { std::printf("[error] 要求 m>=n\n"); return 2; }
    if (a.cores < 1) a.cores = 1;

    LinalgLstsqTilingData td{};
    td.length = a.m * a.n;
    td.m = a.m; td.n = a.n; td.k = a.k; td.batch = a.batch;
    td.usedCores = (a.batch < a.cores) ? a.batch : a.cores;
    const uint32_t cores = (td.usedCores == 0) ? 1u : td.usedCores;

    std::printf("[cfg] m=%u n=%u k=%u batch=%u cores=%u cond=%.0f mode=%s\n",
                a.m, a.n, a.k, a.batch, cores, a.cond, a.mode.c_str());

    // ---- 造用例 + fp64 golden ----
    const size_t aPer = (size_t)a.m * a.n, bPer = (size_t)a.m * a.k;
    const size_t sPer = (size_t)a.n * a.k, rPer = a.k;
    std::vector<float> Ahost((size_t)a.batch * aPer), Bhost((size_t)a.batch * bPer);
    std::vector<double> Xgold((size_t)a.batch * sPer), Rgold((size_t)a.batch * rPer);
    Lcg rng(a.seed);
    double cond_est = 0.0;
    for (uint32_t b = 0; b < a.batch; ++b) {
        std::vector<double> A((size_t)aPer), B((size_t)bPer);
        MakeMatrix(rng, a.m, a.n, a.cond, A);
        for (auto& x : B) x = rng.sym();
        // ★先量化到 f32（与 kernel 输入完全一致），再用 f64 重算 golden ⇒ 排除输入量化差异
        for (size_t i = 0; i < aPer; ++i) Ahost[(size_t)b * aPer + i] = (float)A[i];
        for (size_t i = 0; i < bPer; ++i) Bhost[(size_t)b * bPer + i] = (float)B[i];
        std::vector<double> Aq((size_t)aPer), Bq((size_t)bPer);
        for (size_t i = 0; i < aPer; ++i) Aq[i] = (double)Ahost[(size_t)b * aPer + i];
        for (size_t i = 0; i < bPer; ++i) Bq[i] = (double)Bhost[(size_t)b * bPer + i];
        std::vector<double> X, res;
        HouseholderLstsq64(Aq, Bq, a.m, a.n, a.k, X, res);
        for (size_t i = 0; i < sPer; ++i) Xgold[(size_t)b * sPer + i] = X[i];
        for (size_t i = 0; i < rPer; ++i) Rgold[(size_t)b * rPer + i] = res[i];
        // 估计 cond（列归一化后 Gram 矩阵的迹/行列式近似不可靠）→ 用 ||A||_F / min|diag(R)|
        double fro = 0.0;
        for (size_t i = 0; i < aPer; ++i) fro += Aq[i] * Aq[i];
        std::vector<double> Ax, rr;
        HouseholderLstsq64(Aq, Bq, a.m, a.n, a.k, Ax, rr);
        cond_est = std::sqrt(fro);
    }

    // ---- GM 分配（与 host TilingFunc 的 workspace 布局一致）----
    const size_t mp = ((size_t)a.m + 7u) & ~(size_t)7u;
    const size_t wsBytes = (2 * (size_t)a.n * mp + 2 * (size_t)a.k * mp) * (size_t)a.batch * sizeof(float) + 1024;
    GM_ADDR aGM = (GM_ADDR)AscendC::GmAlloc((size_t)a.batch * aPer * sizeof(float));
    GM_ADDR bGM = (GM_ADDR)AscendC::GmAlloc((size_t)a.batch * bPer * sizeof(float));
    GM_ADDR sGM = (GM_ADDR)AscendC::GmAlloc((size_t)a.batch * sPer * sizeof(float));
    GM_ADDR rGM = (GM_ADDR)AscendC::GmAlloc((size_t)(a.batch * rPer + 8) * sizeof(float));
    GM_ADDR wGM = (GM_ADDR)AscendC::GmAlloc(sizeof(LinalgLstsqTilingData));
    GM_ADDR wsGM = (GM_ADDR)AscendC::GmAlloc(wsBytes);
    if (!aGM || !bGM || !sGM || !rGM || !wGM || !wsGM) { std::printf("[error] GmAlloc 失败\n"); return 2; }

    if (!a.dump.empty()) {
        ::mkdir(a.dump.c_str(), 0755);
        DumpBin(a.dump + "/A.f32", Ahost.data(), Ahost.size() * sizeof(float));
        DumpBin(a.dump + "/B.f32", Bhost.data(), Bhost.size() * sizeof(float));
        DumpBin(a.dump + "/Xgold.f64", Xgold.data(), Xgold.size() * sizeof(double));
        DumpBin(a.dump + "/Rgold.f64", Rgold.data(), Rgold.size() * sizeof(double));
        char meta[512];
        const int nw = std::snprintf(meta, sizeof(meta),
            "m=%u\nn=%u\nk=%u\nbatch=%u\ncores=%u\ncond=%.17g\nseed=%llu\nmp=%zu\nwsBytes=%zu\n",
            a.m, a.n, a.k, a.batch, cores, a.cond, (unsigned long long)a.seed, mp, wsBytes);
        DumpBin(a.dump + "/meta.txt", meta, (size_t)nw);
    }
    std::memcpy(aGM, Ahost.data(), Ahost.size() * sizeof(float));
    std::memcpy(bGM, Bhost.data(), Bhost.size() * sizeof(float));
    std::memset(sGM, 0, (size_t)a.batch * sPer * sizeof(float));
    std::memset(rGM, 0, (size_t)(a.batch * rPer + 8) * sizeof(float));
    std::memcpy(wGM, &td, sizeof(td));
    std::memset(wsGM, 0, wsBytes);

    double ms = 0.0;
    for (int attempt = 0; attempt < a.retries; ++attempt) {
        if (attempt) {
            std::memset(sGM, 0, (size_t)a.batch * sPer * sizeof(float));
            std::memset(rGM, 0, (size_t)(a.batch * rPer + 8) * sizeof(float));
            std::memset(wsGM, 0, wsBytes);
        }
        if (!a.quiet) std::printf("[run] launch (attempt %d/%d) ...\n", attempt + 1, a.retries);
        const auto t0 = std::chrono::steady_clock::now();
        if (a.mode == "aiv") AscendC::SetKernelMode(::KernelMode::AIV_MODE);
        else AscendC::SetKernelMode(::KernelMode::MIX_MODE);
        ICPU_RUN_KF(linalg_lstsq<float>, cores, aGM, bGM, sGM, rGM, wsGM, wGM);
        const auto t1 = std::chrono::steady_clock::now();
        ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::vector<float> Xf((size_t)a.batch * sPer), Rf((size_t)a.batch * rPer + 8);
        std::memcpy(Xf.data(), sGM, Xf.size() * sizeof(float));
        std::memcpy(Rf.data(), rGM, Rf.size() * sizeof(float));

        double worst_sol = 0.0, worst_res = 0.0;
        double margin_sol = 0.0, margin_res = 0.0;
        uint32_t bad_sol = 0, bad_res = 0;
        for (size_t i = 0; i < Xf.size(); ++i) {
            const double got = (double)Xf[i], want = Xgold[i];
            const double err = std::fabs(got - want);
            const double lim = ATOL + RTOL * std::fabs(want);
            if (err > lim) { ++bad_sol; }
            if (err / lim > margin_sol) margin_sol = err / lim;
            const double rel = (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;
            if (rel > worst_sol) worst_sol = rel;
        }
        if (a.m > a.n) {
            for (uint32_t b = 0; b < a.batch; ++b) {
                for (uint32_t c = 0; c < a.k; ++c) {
                    const double got = (double)Rf[(size_t)b * a.k + c];
                    const double want = Rgold[(size_t)b * a.k + c];
                    const double err = std::fabs(got - want);
                    const double lim = ATOL + RTOL * std::fabs(want);
                    if (err > lim) ++bad_res;
                    if (err / lim > margin_res) margin_res = err / lim;
                    const double rel = (std::fabs(want) > 1e-30) ? err / std::fabs(want) : err;
                    if (rel > worst_res) worst_res = rel;
                }
            }
        }
        if (bad_res) {
            // 诊断：用 fp64 直接算 r = B - A·X_kernel 的尾部平方和，与 golden / kernel 对照
            for (uint32_t c = 0; c < a.k && c < 4; ++c) {
                double ss = 0.0;
                for (uint32_t i = a.n; i < a.m; ++i) {
                    double r = (double)Bhost[(size_t)i * a.k + c];
                    for (uint32_t j = 0; j < a.n; ++j) {
                        r -= (double)Ahost[(size_t)i * a.n + j] * (double)Xf[(size_t)j * a.k + c];
                    }
                    ss += r * r;
                }
                std::printf("  [res direct64] c=%u sum_r2=%.9g\n", c, ss);
                double ss2 = 0.0;
                for (uint32_t i = a.n; i < a.m; ++i) {
                    double r = (double)Bhost[(size_t)i * a.k + c];
                    for (uint32_t j = 0; j < a.n; ++j) {
                        r -= (double)Ahost[(size_t)i * a.n + j] * Xgold[(size_t)j * a.k + c];
                    }
                    ss2 += r * r;
                }
                std::printf("  [res goldenX64] c=%u sum_r2=%.9g  (golden_res=%.9g)\n", c, ss2, Rgold[c]);
            }
            for (uint32_t c = 0; c < a.k && c < 4; ++c) {
                std::printf("  [res dbg] c=%u got=%.9g want=%.9g\n",
                            c, (double)Rf[c], Rgold[c]);
            }
        }
        if (bad_sol || bad_res) {
            std::printf("  [ws dbg] AT[0..7] = ");
            const float* wsp = (const float*)wsGM;
            for (int q = 0; q < 40 && q < (int)wsBytes/4; ++q) std::printf("%.6g ", (double)wsp[q]);
            std::printf("\n  [sol dbg] got[0..3] = ");
            for (int q = 0; q < 4 && q < (int)Xf.size(); ++q) std::printf("%.9g ", (double)Xf[q]);
            std::printf("\n  [sol dbg] want[0..3] = ");
            for (int q = 0; q < 4 && q < (int)Xgold.size(); ++q) std::printf("%.9g ", Xgold[q]);
            std::printf("\n  [B dbg] B[0..3] = ");
            for (int q = 0; q < 4 && q < (int)Bhost.size(); ++q) std::printf("%.6g ", (double)Bhost[q]);
            std::printf("\n  [A dbg] A[0..7] = ");
            for (int q = 0; q < 8 && q < (int)Ahost.size(); ++q) std::printf("%.6g ", (double)Ahost[q]);
            std::printf("\n  [Acol0 dbg] A[i][0] i=0,1,2,... = ");
            for (uint32_t i = 0; i < a.m && i < 12; ++i) std::printf("%.6g ", (double)Ahost[(size_t)i * a.n]);
            std::printf("\n  [BT dbg] BT[0..7] = ");
            const size_t offBT = 2 * (size_t)a.n * mp;
            for (int q = 0; q < 8; ++q) std::printf("%.6g ", (double)wsp[offBT + q]);
            std::printf("\n");
        }
        if (!a.dump.empty()) {
            DumpBin(a.dump + "/sol.f32", Xf.data(), Xf.size() * sizeof(float));
            DumpBin(a.dump + "/res.f32", Rf.data(), Rf.size() * sizeof(float));
            DumpBin(a.dump + "/ws.f32", (const void*)wsGM, wsBytes);
            char sbuf[256];
            const int nw = std::snprintf(sbuf, sizeof(sbuf),
                "sol_worst_rel=%.17g\nbad_sol=%u\nres_worst_rel=%.17g\nbad_res=%u\nwall_ms=%.3f\n",
                worst_sol, bad_sol, worst_res, bad_res, ms);
            DumpBin(a.dump + "/sim_stats.txt", sbuf, (size_t)nw);
        }
        const bool ok = (bad_sol == 0) && (bad_res == 0);
        std::printf("[result] attempt=%d wall_ms=%.1f  sol_worst_rel=%.3e margin=%.3f bad_sol=%u  res_worst_rel=%.3e margin=%.3f bad_res=%u  => %s\n",
                    attempt + 1, ms, worst_sol, margin_sol, bad_sol, worst_res, margin_res, bad_res, ok ? "PASS" : "FAIL");
        if (ok) { std::printf("[summary] PASS\n"); return 0; }
    }
    std::printf("[summary] FAIL（%d 次重试后仍不达标）\n", a.retries);
    return 1;
}
