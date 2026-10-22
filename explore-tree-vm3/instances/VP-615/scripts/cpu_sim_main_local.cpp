// cpu_sim_main.cpp —— eigh CPU 仿真 harness（官方模板形态 kernel 入口）
//
// 目标：让**官方模板形态**的 kernel（`template <typename DT_A> __global__ __aicore__ void
//       linalg_eigh(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR)`）在 CPU 域直接跑起来，
//       产出**可复现**的正确性判据 + **真值**指标，并如实暴露仿真器缺陷。
//
// 依据：docs/架构契约-官方原型.md §2(数据契约) §3.3(kernel 入口) §7(目录纪律) §9(指标口径)
// 参考：src/tests/cpu_twin_main.cpp（已跑通的 CPU 域 harness）
//
// ★诚实边界（不重复三遍，只说一次，但必须说）
//   - `tikicpulib` 是**功能仿真器**，不提供周期/吞吐计数。本 harness 打印的
//     `cpu_wall_ms` 是 **CPU 仿真墙钟，仅供相对比较，不代表真机性能**。
//   - `sweeps / rotations / flops / gm_bytes / ub_peak` 是 kernel 侧**计数出来的真值**
//     （不是从仿真器性能计数器读的）。
//
// 编译见同目录 build_and_run.sh。

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <algorithm>
#include <unistd.h>

#include "tikicpulib.h"
#include "kern_fwk.h"

#include "linalg_eigh_tiling.h"     // ★唯一真源：由 -I 决定（见 build_and_run.sh --tiling-dir）
#include "cpu_sim_metrics.h"

// ---- 官方 kernel 入口（契约 §3.3，冻结签名；定义在 kernel 翻译单元里）----
template <typename DT_A>
__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors,
                                       GM_ADDR workspace, GM_ADDR tiling);

namespace {

// ===========================================================================
// 判分口径（与 ref/run_check.py 的 TASK-BRIEF §1.1 口径一致）
//   特征值：逐元素 |Δλ| <= 1e-4 + 1e-4*|λ_golden|
//   正交性：‖QᵀQ − I‖_F <= 1e-4
//   重构  ：‖A_eff − QΛQᵀ‖_F <= 1e-4 * ‖A_eff‖_F
// ===========================================================================
constexpr double CRIT = 1e-4;

struct Args {
    uint32_t n = 8;
    uint32_t batch = 1;
    uint32_t uplo = 0;            // 0='L', 1='U'
    uint32_t cores = 1;           // SetBlockDim / ICPU_RUN_KF 的 numBlocks
    uint32_t maxSweeps = 100;
    double   tol = 1e-6;
    int      retries = 8;
    int      repeat = 1;
    std::string kcase = "random"; // random | blocks | diag | identity
    std::string mode = "aiv";     // aiv | mix
    bool     allowEmpty = false;  // 官方空骨架：预期无产出
    bool     keepCwd = false;     // 不切到 /tmp（默认切，遵守契约 §7）
    bool     quiet = false;
};

// ---- 确定性伪随机（不用 numpy，保证同 seed 同矩阵）----
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed ? seed : 88172645463325252ull) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 32); }
    double unit() { return (double)next() / 4294967296.0; }   // [0,1)
};

// ---- 主机侧独立参考：fp64 循环 Jacobi（与 kernel 实现无关，用作 golden）----
void JacobiRef64(std::vector<double> A, int n, std::vector<double>& w) {
    for (int sweep = 0; sweep < 200; ++sweep) {
        double off = 0.0;
        for (int p = 0; p + 1 < n; ++p)
            for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
        if (std::sqrt(2.0 * off) < 1e-14) break;
        for (int p = 0; p + 1 < n; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                if (apq == 0.0) continue;
                const double app = A[p * n + p], aqq = A[q * n + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0 ? 1.0 : -1.0) / (std::fabs(tau) + std::hypot(1.0, tau));
                const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
                for (int k = 0; k < n; ++k) {
                    if (k == p || k == q) continue;
                    const double akp = A[k * n + p], akq = A[k * n + q];
                    A[k * n + p] = A[p * n + k] = c * akp - s * akq;
                    A[k * n + q] = A[q * n + k] = s * akp + c * akq;
                }
                A[p * n + p] = app - t * apq;
                A[q * n + q] = aqq + t * apq;
                A[p * n + q] = A[q * n + p] = 0.0;
            }
        }
    }
    w.resize(n);
    for (int i = 0; i < n; ++i) w[i] = A[i * n + i];
    std::sort(w.begin(), w.end());
}

// ---- 造用例：只写选中三角；另一三角注入 1e30 垃圾（契约 §2 实测行为）----
// 每个 batch 用**不同**的矩阵（顺带压 kernel 的 batch 索引 Ab = A + b*n*n）。
// Aout 写满 batch*n*n；返回**本 batch** 的 A_eff（行主序，fp64，用于复算）
std::vector<double> MakeCaseBatch(const Args& a, uint32_t b, std::vector<float>& Aout) {
    const int n = (int)a.n;
    std::vector<double> Aeff((size_t)n * n, 0.0);
    const float GARBAGE = 1e30f;

    auto put = [&](int i, int j, double v) {           // 写入并同步 A_eff（对称）
        Aout[(size_t)i * n + j] = (float)v;
        Aeff[(size_t)i * n + j] = v;
        Aeff[(size_t)j * n + i] = v;
    };

    std::vector<double> sym((size_t)n * n, 0.0);
    if (a.kcase == "identity") {
        for (int i = 0; i < n; ++i) sym[(size_t)i * n + i] = 1.0;
    } else if (a.kcase == "diag") {
        for (int i = 0; i < n; ++i) sym[(size_t)i * n + i] = 1.0 + 0.5 * i;
    } else if (a.kcase == "blocks") {
        // 2x2 块对角：[[d,o],[o,d]] → λ = d±|o|，**闭式可核**（batch 只做平移，保持互异）
        const double shift = 0.25 * b;
        for (int k = 0; 2 * k + 1 < n; ++k) {
            const double d = shift + 2.0 * k, o = 0.5;
            sym[(size_t)(2 * k) * n + 2 * k] = d;
            sym[(size_t)(2 * k + 1) * n + 2 * k + 1] = d;
            sym[(size_t)(2 * k) * n + 2 * k + 1] = o;
            sym[(size_t)(2 * k + 1) * n + 2 * k] = o;
        }
        if (n % 2) sym[(size_t)(n - 1) * n + (n - 1)] = shift + 2.0 * (n / 2);
    } else {                                            // random 稠密对称
        Lcg rng(0xC0FFEEull + (uint64_t)n * 1315423911ull + (uint64_t)b * 2654435761ull);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j <= i; ++j) {
                const double v = rng.unit() - 0.5;
                sym[(size_t)i * n + j] = v;
                sym[(size_t)j * n + i] = v;
            }
    }

    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const bool selected = (a.uplo == 0) ? (i >= j) : (i <= j);
            if (selected) put(i, j, sym[(size_t)i * n + j]);
            else          Aout[(size_t)i * n + j] = GARBAGE;   // ★ 未选中三角 = 垃圾
        }
    return Aeff;
}

// ---- 三项判据 + 排序判据 ----
struct Verdict {
    double orth = 0, recon = 0, anorm = 0;
    double eig_abs = 0, eig_scaled = 0;
    bool order_ok = false, orth_ok = false, recon_ok = false, eig_ok = false;
    bool all_ok = false;
};

Verdict Judge(const std::vector<double>& Aeff, const std::vector<float>& w,
              const std::vector<float>& V, int n) {
    Verdict v;
    // V 是**列主序**：Q(r,c) = V[c*n + r]
    auto Q = [&](int r, int c) { return (double)V[(size_t)c * n + r]; };

    double orth2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double dot = 0.0;
            for (int k = 0; k < n; ++k) dot += Q(k, i) * Q(k, j);
            const double d = dot - (i == j ? 1.0 : 0.0);
            orth2 += d * d;
        }
    v.orth = std::sqrt(orth2);

    double rec2 = 0.0, an2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double qlq = 0.0;
            for (int k = 0; k < n; ++k) qlq += Q(i, k) * (double)w[k] * Q(j, k);
            const double d = Aeff[(size_t)i * n + j] - qlq;
            rec2 += d * d;
            an2 += Aeff[(size_t)i * n + j] * Aeff[(size_t)i * n + j];
        }
    v.anorm = std::sqrt(an2);
    v.recon = (v.anorm > 0) ? std::sqrt(rec2) / v.anorm : std::sqrt(rec2);

    std::vector<double> lam_ref;
    JacobiRef64(Aeff, n, lam_ref);
    double absmax = 0.0, scaled = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = std::fabs((double)w[i] - lam_ref[i]);
        absmax = std::max(absmax, d);
        scaled = std::max(scaled, d / (CRIT + CRIT * std::fabs(lam_ref[i])));
    }
    v.eig_abs = absmax;
    v.eig_scaled = scaled;

    v.order_ok = true;
    for (int i = 1; i < n; ++i) if (w[i] < w[i - 1]) v.order_ok = false;
    v.orth_ok = (v.orth <= CRIT);
    v.recon_ok = (v.recon <= CRIT);
    v.eig_ok = (v.eig_scaled <= 1.0);
    v.all_ok = v.order_ok && v.orth_ok && v.recon_ok && v.eig_ok;
    return v;
}

void Usage() {
    std::printf(
        "用法: cpu_sim_main [options]\n"
        "  --n=<N>              矩阵阶（默认 8）\n"
        "  --batch=<B>          批数（默认 1）\n"
        "  --uplo=L|U           选中三角（默认 L）\n"
        "  --cores=<K>          SetBlockDim / numBlocks（默认 1）\n"
        "  --tol=<T>            收敛阈值（默认 1e-6）\n"
        "  --max-sweeps=<S>     最大扫描轮数（默认 100）\n"
        "  --case=<name>        random|blocks|diag|identity（默认 random）\n"
        "  --mode=aiv|mix       SetKernelMode（默认 aiv，见 README §3）\n"
        "  --retries=<R>        GM 回读失败的最大重试次数（默认 8）\n"
        "  --repeat=<R>         重复测量取最小墙钟（默认 1）\n"
        "  --allow-empty        官方空骨架：接受「无产出」（Init/Process 为空）\n"
        "  --keep-cwd           不切到 /tmp（默认会切，见契约 §7）\n");
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto val = [&](const char* k, std::string& out) -> bool {
            const std::string pre = std::string(k) + "=";
            if (s.rfind(pre, 0) == 0) { out = s.substr(pre.size()); return true; }
            return false;
        };
        std::string v;
        if (val("--n", v)) a.n = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        else if (val("--batch", v)) a.batch = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        else if (val("--cores", v)) a.cores = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        else if (val("--tol", v)) a.tol = strtod(v.c_str(), nullptr);
        else if (val("--max-sweeps", v)) a.maxSweeps = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        else if (val("--retries", v)) a.retries = (int)strtol(v.c_str(), nullptr, 10);
        else if (val("--repeat", v)) a.repeat = (int)strtol(v.c_str(), nullptr, 10);
        else if (val("--case", v)) a.kcase = v;
        else if (val("--mode", v)) a.mode = v;
        else if (val("--uplo", v)) a.uplo = (v == "U" || v == "u" || v == "1") ? 1u : 0u;
        else if (s == "--allow-empty") a.allowEmpty = true;
        else if (s == "--keep-cwd") a.keepCwd = true;
        else if (s == "--quiet") a.quiet = true;
        else if (s == "--help" || s == "-h") { Usage(); return 0; }
        else { std::printf("[warn] 未知参数: %s\n", s.c_str()); }
    }
    if (a.n < 1) { std::printf("[error] n 必须 >= 1\n"); return 2; }
    if (a.cores < 1) a.cores = 1;

    // ★契约 §7 纪律：仿真器把 `cceprint/`、`npuchk/`、`stub_reg.log` 写在 **cwd**。
    //   光靠"记得 cd /tmp"靠不住 —— 本 harness 开发期就真踩过一次：手跑 ./app_cpu 时
    //   cwd 在项目树里 → work/cpu_sim/ 下多出 cceprint/ npuchk/ stub_reg.log。
    //   这里让 harness **自己**切到 /tmp，把纪律变成结构性保证；--keep-cwd 可关闭。
    if (!a.keepCwd) {
        const char* d = getenv("CPU_SIM_RUN_DIR");
        if (d == nullptr || d[0] == '\0') d = "/tmp";
        if (chdir(d) != 0) std::printf("[warn] chdir(%s) 失败，运行产物可能落在当前目录\n", d);
    }
    {
        char cwdBuf[4096] = {0};
        if (getcwd(cwdBuf, sizeof(cwdBuf)) != nullptr)
            std::printf("[cfg] cwd=%s  （cceprint/ npuchk/ stub_reg.log 落在此处）\n", cwdBuf);
    }

    // ---- tiling 构造（契约 §3.1；官方字段 length 首位且语义不变）----
    LinalgEighTilingData td{};
    std::memset(&td, 0, sizeof(td));
    td.length = a.batch * a.n * a.n;
    td.n = a.n;
    td.batch = a.batch;
    td.uplo = a.uplo;
    // [W25-V615] 本实例用**项目真实 tiling 头**（变体自带 safe128 版本：length,batch,n,uplo,
    //   strideN,numBlocks,maxSweeps,tol,reorthEps,reserve0），故不能写 harness 契约头里的
    //   aivCores/batchPerCore/ubMode/ubRows（那些字段在项目 struct 中不存在 → 编译失败）。
    //   语义等价：ubMode 在本 kernel 中不参与决策（n>128 由 kernel 守卫直接 return），
    //   仅用于 harness 打印；因此降级为局部变量。
    td.batch = a.batch;
    td.n = a.n;
    td.uplo = a.uplo;
    td.strideN = a.n;          // kernel 只 (void)stride，不参与数值
    td.numBlocks = a.cores;    // 同上，仅记录
    td.maxSweeps = a.maxSweeps;
    td.tol = (float)a.tol;
    const uint32_t ubModeProbe = (a.n <= 128) ? 0u : 1u;

    std::printf("=== eigh CPU 仿真 harness (tikicpulib) ===\n");
    std::printf("[cfg] n=%u batch=%u uplo=%c cores=%u tol=%g maxSweeps=%u ubMode=%u "
                "kernelMode=%s retries=%d\n",
                a.n, a.batch, a.uplo ? 'U' : 'L', a.cores, td.tol, td.maxSweeps, ubModeProbe,
                a.mode.c_str(), a.retries);
    std::printf("[cfg] sizeof(LinalgEighTilingData)=%zu bytes（host/kernel 共享契约）\n",
                sizeof(LinalgEighTilingData));

    // ---- 造用例 ----
    const size_t aElems = (size_t)a.batch * a.n * a.n;
    const size_t wElems = (size_t)a.batch * a.n;
    const size_t vElems = (size_t)a.batch * a.n * a.n;

    std::vector<float> Ahost(aElems, 0.0f);
    std::vector<std::vector<double>> AeffList(a.batch);
    for (uint32_t b = 0; b < a.batch; ++b) {
        std::vector<float> one((size_t)a.n * a.n, 0.0f);
        AeffList[b] = MakeCaseBatch(a, b, one);
        std::memcpy(Ahost.data() + (size_t)b * a.n * a.n, one.data(), one.size() * sizeof(float));
    }
    if (a.n > 128)
        std::printf("[warn] n=%u > UB_N_MAX=128：契约 §5.2 要求走 GM 分块（ubMode=1），"
                    "但本 harness 的**桩 kernel 只实现 UB 全驻**；此处结果仅代表 UB 路径，"
                    "真 kernel 就绪后请用 --kernel=<W2 路径> 重跑。\n", a.n);

    // ---- GM 分配 ----
    GM_ADDR aGM = (GM_ADDR)AscendC::GmAlloc(aElems * sizeof(float));
    GM_ADDR wGM = (GM_ADDR)AscendC::GmAlloc(wElems * sizeof(float));
    GM_ADDR vGM = (GM_ADDR)AscendC::GmAlloc(vElems * sizeof(float));
    GM_ADDR tGM = (GM_ADDR)AscendC::GmAlloc(sizeof(LinalgEighTilingData));
    // workspace 同时承载指标回传：每核一段 CpuSimMetrics。
    // ★槽位数必须**大于 cores**：tikicpulib 在 MIX 模式下会 fork 出 2*cores 个核进程
    //   （numBlocks=1 → AIC_0 + AIV_0 + AIV_1），多余核的 blockIdx 会超出 cores。
    //   这里留 2*cores+8 的余量；kernel 侧也只让"真的做了活"的核写指标（双保险）。
    const uint32_t wsSlots = 2 * a.cores + 8;
    const size_t wsBytes = (size_t)wsSlots * sizeof(CpuSimMetrics);
    GM_ADDR wsGM = (GM_ADDR)AscendC::GmAlloc(wsBytes);
    if (!aGM || !wGM || !vGM || !tGM || !wsGM) { std::printf("[error] GmAlloc 失败\n"); return 2; }

    std::memset(aGM, 0, aElems * sizeof(float));
    std::memcpy(aGM, Ahost.data(), aElems * sizeof(float));
    std::memcpy(tGM, &td, sizeof(td));

    // ---- 启动（★含重试；★SetKernelMode 见 README §3）----
    std::vector<float> w(wElems, 0.0f), V(vElems, 0.0f);
    std::vector<CpuSimMetrics> met(wsSlots);
    int attempts = 0;
    int metCores = 0;
    bool v_nontrivial = false;
    double best_ms = 1e30, sum_ms = 0.0;
    int measured = 0;

    for (; attempts < a.retries; ++attempts) {
        std::memset(wGM, 0, wElems * sizeof(float));
        std::memset(vGM, 0, vElems * sizeof(float));
        std::memset(wsGM, 0, wsBytes);
        std::memset(met.data(), 0, wsBytes);

        if (!a.quiet) std::printf("[run] launching kernel (attempt %d/%d) ...\n", attempts + 1, a.retries);

        const auto t0 = std::chrono::steady_clock::now();
        // ★关键：ICPU_RUN_KF 默认会让 AIC 与 AIV **同时**执行同一份 kernel（fork 出 2N 个进程）。
        //   CPU 仿真里 UB 是跨进程同址共享的（README §3 实测），并发核会互相踩踏 UB，
        //   表现为"所有核 exit success 但结果随机全零"。SetKernelMode(AIV_MODE) 只留 AIV 执行，
        //   实测把失败率从 47% 降到 0%。--mode=mix 可复现该缺陷。
        if (a.mode == "aiv") AscendC::SetKernelMode(::KernelMode::AIV_MODE);
        else                 AscendC::SetKernelMode(::KernelMode::MIX_MODE);
        ICPU_RUN_KF(linalg_eigh<float>, a.cores, aGM, wGM, vGM, wsGM, tGM);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::memcpy(w.data(), wGM, wElems * sizeof(float));
        std::memcpy(V.data(), vGM, vElems * sizeof(float));
        std::memcpy(met.data(), wsGM, wsBytes);

        metCores = 0;
        for (uint32_t k = 0; k < wsSlots; ++k)
            if (met[k].magic == CPU_SIM_METRICS_MAGIC) ++metCores;

        v_nontrivial = false;
        for (float x : V) if (x != 0.0f) { v_nontrivial = true; break; }
        bool w_nontrivial = false;
        for (float x : w) if (x != 0.0f) { w_nontrivial = true; break; }

        // ★成功判据 = **载荷**（eigenvectors）非全零。
        //   注意：**不能**把"指标 magic 命中"当成成功 —— 实测 mix 模式下 UB 竞争会
        //   只毁掉 V 而指标结构仍完好，若拿 magic 判成功就会把失败当成功、重试永不触发
        //   （本 harness 初版就踩过这个坑，见 README §5）。正确 kernel 的 V 是正交阵，
        //   除 n=0 外不可能全零，故这是可靠的成功标志。
        if (v_nontrivial || w_nontrivial) {
            best_ms = std::min(best_ms, ms);
            sum_ms += ms;
            ++measured;
            if (measured >= a.repeat) break;
            // 已成功但还要多测几轮墙钟：继续循环（attempts 计数继续累加，如实反映总尝试数）
            continue;
        }
        if (a.allowEmpty && attempts + 1 >= a.retries) {
            best_ms = std::min(best_ms, ms);
            std::printf("[run] 无产出 —— --allow-empty 已开启（官方空骨架 Init/Process 为空，符合预期）\n");
            break;
        }
        std::printf("[run] GM 回读为空（UB 跨进程竞争 / 核未产出）—— retry\n");
    }
    std::printf("[run] attempts=%d  cores_with_metrics=%d/%u  V_nontrivial=%s\n",
                attempts + 1, metCores, a.cores, v_nontrivial ? "yes" : "no");
    if (measured > 0)
        std::printf("[run] cpu_wall_ms min=%.3f mean=%.3f over %d ok-run(s)"
                    "   ⚠️ CPU 仿真墙钟，非真机性能，仅供相对比较\n",
                    best_ms, sum_ms / measured, measured);

    // [W25-V615] 输出 bit 级指纹（FNV-1a 64）：判 K 变体是否改变数值/特征向量（逐位比较用）
    {
        auto fnv = [](const std::vector<float>& v) -> unsigned long long {
            unsigned long long h = 1469598103934665603ull;
            const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
            for (size_t i = 0; i < v.size() * sizeof(float); ++i) { h ^= p[i]; h *= 1099511628211ull; }
            return h;
        };
        std::printf("[fp] w_fnv1a64=%016llx  V_fnv1a64=%016llx  w_elems=%zu V_elems=%zu\n",
                    fnv(w), fnv(V), w.size(), V.size());
    }

    const bool produced = v_nontrivial || metCores > 0;

    // ---- 真值指标聚合（多核：计数类求和，峰值类取 max）----
    if (produced) {
        uint64_t sweeps = 0, rot = 0, flops = 0, gmb = 0, iters = 0;
        uint32_t ubPeak = 0, doneBatch = 0;
        float offFinal = 0.f, normA = 0.f;
        for (uint32_t k = 0; k < wsSlots; ++k) {
            if (met[k].magic != CPU_SIM_METRICS_MAGIC) continue;
            sweeps += met[k].sweeps; rot += met[k].rotations;
            flops += met[k].flops; gmb += met[k].gm_bytes; iters += met[k].off_diag_iters;
            ubPeak = std::max(ubPeak, met[k].ub_peak_bytes);
            doneBatch += met[k].cores_active;
            offFinal = std::max(offFinal, met[k].off_norm_final);
            normA = std::max(normA, met[k].norm_a_final);
        }
        std::printf("--- 真值指标（kernel 侧计数，非仿真器性能计数器）---\n");
        std::printf("    [口径] 多 batch / 多核时：计数类为**求和**，ub_peak 为 max，norm_A/off_norm 为 max\n");
        std::printf("[metric] sweeps        = %llu        (扫描轮数，真值)\n", (unsigned long long)sweeps);
        std::printf("[metric] rotations     = %llu        (实际 Jacobi 旋转次数，真值)\n", (unsigned long long)rot);
        std::printf("[metric] flops         = %llu        (乘/加各计 1，真值计数)\n", (unsigned long long)flops);
        std::printf("[metric] gm_bytes      = %llu        (GM 逻辑访问字节，真值计数，未计 cache line 放大)\n", (unsigned long long)gmb);
        std::printf("[metric] ub_peak       = %u bytes   (InitBuffer 声明量，真值)\n", ubPeak);
        std::printf("[metric] off_diag_iters= %llu        (收敛判据迭代次数)\n", (unsigned long long)iters);
        std::printf("[metric] off_norm_final= %.6e  norm_A=%.6e  (收敛判据 off<=tol*normA=%g)\n",
                    offFinal, normA, (double)td.tol * normA);
        std::printf("[metric] batch_done    = %u / %u\n", doneBatch, a.batch);
        std::printf("[metric] flops_model   = %llu        (契约 §9 口径 12n*rotations，供对拍)\n",
                    (unsigned long long)(12ull * rot * a.n));
    }

    // ---- 三项判据 ----
    if (!produced) {
        if (a.allowEmpty) {
            std::printf("--- 判据 ---\n[verdict] SKIPPED（--allow-empty：kernel 未产出，判据不适用）\n");
        } else {
            std::printf("--- 判据 ---\n[verdict] FAIL（kernel 未产出任何结果）\n");
        }
    } else if (!v_nontrivial) {
        std::printf("--- 判据 ---\n[verdict] FAIL（eigenvectors 全 0；已重试 %d 次）\n", attempts + 1);
    } else {
        // 多 batch 时逐 batch 判据，取最差值
        Verdict worst;
        worst.orth = worst.recon = worst.eig_scaled = worst.eig_abs = 0.0;
        worst.order_ok = worst.orth_ok = worst.recon_ok = worst.eig_ok = true;
        worst.all_ok = true;
        for (uint32_t b = 0; b < a.batch; ++b) {
            std::vector<float> wb(w.begin() + (size_t)b * a.n, w.begin() + (size_t)(b + 1) * a.n);
            std::vector<float> Vb(V.begin() + (size_t)b * a.n * a.n,
                                  V.begin() + (size_t)(b + 1) * a.n * a.n);
            const Verdict v = Judge(AeffList[b], wb, Vb, (int)a.n);
            worst.orth = std::max(worst.orth, v.orth);
            worst.recon = std::max(worst.recon, v.recon);
            worst.eig_abs = std::max(worst.eig_abs, v.eig_abs);
            worst.eig_scaled = std::max(worst.eig_scaled, v.eig_scaled);
            worst.anorm = v.anorm;
            worst.order_ok &= v.order_ok; worst.orth_ok &= v.orth_ok;
            worst.recon_ok &= v.recon_ok; worst.eig_ok &= v.eig_ok;
            worst.all_ok &= v.all_ok;
        }
        std::printf("--- 三项判据（口径：TASK-BRIEF §1.1 / ref/run_check.py）---\n");
        std::printf("[crit1] 非降序排序                                          %s\n", worst.order_ok ? "PASS" : "FAIL");
        std::printf("[crit2] ||Q^T Q - I||_F                    = %.6e  (<=1e-4)  %s\n",
                    worst.orth, worst.orth_ok ? "PASS" : "FAIL");
        std::printf("[crit3] ||A_eff - Q L Q^T||_F/||A_eff||_F   = %.6e  (<=1e-4)  %s\n",
                    worst.recon, worst.recon_ok ? "PASS" : "FAIL");
        std::printf("[crit4] max|dlam| = %.6e ; scaled = %.6e (<=1)  %s\n",
                    worst.eig_abs, worst.eig_scaled, worst.eig_ok ? "PASS" : "FAIL");
        std::printf("[verdict] %s\n", worst.all_ok ? "ALL PASS" : "FAIL");
    }

    if (!a.quiet && a.n <= 16) {
        std::printf("--- 明细（n<=16 才打印）---\n[host] w =");
        for (size_t i = 0; i < w.size() && i < 64; ++i) std::printf(" %.6f", w[i]);
        std::printf("\n");
        std::vector<double> lam;
        JacobiRef64(AeffList[0], (int)a.n, lam);
        std::printf("[gold] w =");
        for (size_t i = 0; i < lam.size() && i < 64; ++i) std::printf(" %.6f", lam[i]);
        std::printf("   (fp64 独立参考)\n");
    }

    AscendC::GmFree((void*)aGM); AscendC::GmFree((void*)wGM);
    AscendC::GmFree((void*)vGM); AscendC::GmFree((void*)tGM);
    AscendC::GmFree((void*)wsGM);
    return 0;
}
