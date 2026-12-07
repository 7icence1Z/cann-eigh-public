// ============================================================================
// algo_reference.cpp — W2 / GM 分块 eigh：**纯 C++ 功能等价实现**（真实可编译可运行）
// ----------------------------------------------------------------------------
// 目的：在**没有 cmake / 没有 ASC 代码生成**的本机上，为
//       work/kernel_block/linalg_eigh_block.h（Ascend C 版，未经编译验证）
//       提供一个**逐字节可对拍**的算法等价物，并真实产出：
//         outSweeps / outRotations / outGmBytes
//
// 建模方式：
//   * GM  = std::vector<float>（Awork n×n、Qwork n×n），每一次搬运都记账
//   * UB  = 定长 std::vector<float>，容量 = 184KB（910B 实测可用 Vector UB）
//   * 每次 DataCopy(GM→UB) / DataCopy(UB→GM) 都累加 **payload 字节数** 与调用次数
//   * 数据搬运语义、分块尺寸（ubRows R）、算法步骤与 .h 中 Ascend C 版**一一对应**
//
// 【诚实标注】
//   * 本文件的**算法**已验证；.h 里的 Vector/DataCopy API 版**未经编译**。
//   * 本文件给出的是 **L1 算法级真值**（字节计数、sweeps、rotations），
//     **不是**真机性能；任何 ms 数字都是 CPU 墙钟，仅供相对比较。
//
// 用法:
//   algo_reference n [--uplo L|U] [--tol 1e-6] [--maxsweeps 100]
//                    [--ubrows 0] [--garbage 1e30] [--model roundpar|pairavise]
//                    [--dump /tmp/out.bin] [--quiet]
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <cstdint>
#include <string>
#include <vector>
#include <algorithm>

// ---------------------------------------------------------------- 常量（对齐契约）
static const uint32_t UB_USABLE_BYTES = 188416;   // 910B Vector 可用 UB = 184KB（契约 §5.1）
static const uint32_t STRIP_BUDGET_BYTES = 61440; // 契约 §5.2: R·n·4 ≤ 60KB
static const uint32_t MGS_PANEL_BYTES = 49152;    // MGS 列面板预算 48KB
static int g_mgsPasses = 2;   // MGS 跨面板投影的再正交化遍数（可 --mgs-passes 调）

// ---------------------------------------------------------------- GM/UB 仿真
struct Traffic {
    uint64_t rd = 0, wr = 0, calls = 0;
    uint64_t bytes() const { return rd + wr; }
    void merge(const Traffic& o) { rd += o.rd; wr += o.wr; calls += o.calls; }
};

struct GmSim {
    std::vector<float> buf;
    Traffic t;
    void resize(size_t n) { buf.assign(n, 0.0f); }
    inline void read(float* dst, size_t off, size_t cnt) {
        std::memcpy(dst, buf.data() + off, cnt * sizeof(float));
        t.rd += cnt * 4; t.calls += 1;
    }
    inline void write(size_t off, const float* src, size_t cnt) {
        std::memcpy(buf.data() + off, src, cnt * sizeof(float));
        t.wr += cnt * 4; t.calls += 1;
    }
};

// UB 缓冲区集合（容量按 910B 184KB 校验，见 CheckUbBudget）
struct UbSim {
    std::vector<float> stripA;  // R×n   —— A 的列通道 / 行条带
    std::vector<float> stripQ;  // R×n   —— Q 的列通道
    std::vector<float> rowA, rowB; // n  —— A 行通道（行对 (p,q) 的两行）
    std::vector<float> d;       // n    —— UB 常驻对角（★精确维护，零 GM 流量）
    std::vector<float> ccs, sss, tts, apq; // n/2 —— 本轮旋转参数
    std::vector<int32_t> mate;  // n    —— partner（-1 = 本轮未配对，奇数 n 会出现）
    std::vector<float> panelB;  // n*W  —— MGS 面板
    std::vector<float> panelK;  // n*W  —— MGS 前一列面板
    std::vector<float> Cmat;    // W*W  —— MGS 跨块投影系数
    std::vector<float> tmp;     // 归约临时
    uint64_t peakBytes = 0;
};

// ---------------------------------------------------------------- round-robin 配对
// 必须与 ref/jacobi_ref.py::_round_robin_rounds **逐对同序**（契约 §5.3）
struct Pair { int p, q; };

static inline int pymod(int a, int m) { int r = a % m; return r < 0 ? r + m : r; }

static std::vector<std::vector<Pair>> RoundRobinRounds(int n) {
    const int m2 = (n % 2 == 0) ? n : n + 1;
    std::vector<std::vector<Pair>> rounds;
    rounds.reserve(m2 - 1);
    for (int r = 0; r < m2 - 1; ++r) {
        std::vector<int> ps, qs;
        ps.push_back(m2 - 1);  qs.push_back(r);
        for (int i = 1; i < m2 / 2; ++i) {
            ps.push_back(pymod(r + i, m2 - 1));
            qs.push_back(pymod(r - i, m2 - 1));
        }
        std::vector<Pair> out;
        for (size_t t = 0; t < ps.size(); ++t) {
            int a = ps[t], b = qs[t];
            if (a > b) std::swap(a, b);
            if (a < n && b < n) out.push_back(Pair{a, b});   // 丢弃含虚拟索引的对
        }
        rounds.push_back(std::move(out));
    }
    return rounds;
}

// ---------------------------------------------------------------- 旋转参数（契约 §5.4，冻结）
static inline void ComputeRotation(float app, float aqq, float apq,
                                   float& t, float& c, float& s) {
    if (apq == 0.0f) { t = 0.0f; c = 1.0f; s = 0.0f; return; }
    const double tau = (double)(aqq - app) / (double)(2.0 * (double)apq);
    const double at = std::fabs(tau);
    const double h  = std::hypot(1.0, tau);                 // 防 tau^2 上溢
    double tt = 1.0 / (at + h);
    if (tau < 0.0) tt = -tt;
    t = (float)tt;
    c = (float)(1.0 / std::sqrt(1.0 + tt * tt));
    s = (float)(tt * (1.0 / std::sqrt(1.0 + tt * tt)));
}

// ============================================================================
//  主求解：GM 分块 two-sided Jacobi + 块状 MGS
// ============================================================================
struct Result {
    int      sweeps = 0;
    int64_t  rotations = 0;
    uint64_t gmBytes = 0;        // DataCopy payload 字节数（契约 §9 口径）
    uint64_t gmRead = 0, gmWrite = 0;
    uint64_t dcCalls = 0;
    uint64_t gatherBytes = 0;    // 其中 a_pq 跨步小搬运
    uint64_t gatherBurstBytes = 0; // 若每次单元素搬运按 32B 突发计
    uint64_t offScanBytes = 0;   // 收敛判据扫描
    uint64_t mgsBytes = 0;
    uint64_t initBytes = 0, outputBytes = 0;
    uint64_t ubPeak = 0;
    bool     converged = false;
    float    finalOffRatio = 0.0f;
    float    incrOffRatio = 0.0f;  // 增量式（anorm2 - Σd²）交叉验证
    double   wallSec = 0.0;
    int      usedR = 0, usedW = 0;   // ★ 求解器**实际**使用的条带行数与 MGS 面板宽
};

// UPLO 单三角初始化：**只读选中三角**（未选中三角可能是 1e30 垃圾）
static void InitAwork(GmSim& A, const std::vector<float>& Ain, int n, int uplo,
                      Traffic& t) {
    std::vector<float> seg(n);
    for (int i = 0; i < n; ++i) {
        if (uplo == 0) {                       // 'L': 读 A[i][0..i]
            const size_t off = (size_t)i * n;
            std::memcpy(seg.data(), Ain.data() + off, (i + 1) * sizeof(float));
            t.rd += (uint64_t)(i + 1) * 4; t.calls += 1;
            for (int j = 0; j <= i; ++j) {
                A.buf[(size_t)i * n + j] = seg[j];
                A.buf[(size_t)j * n + i] = seg[j];      // 对称补全
            }
        } else {                               // 'U': 读 A[i][i..n-1]
            const size_t off = (size_t)i * n + i;
            const int cnt = n - i;
            std::memcpy(seg.data(), Ain.data() + off, cnt * sizeof(float));
            t.rd += (uint64_t)cnt * 4; t.calls += 1;
            for (int j = i; j < n; ++j) {
                A.buf[(size_t)i * n + j] = seg[j - i];
                A.buf[(size_t)j * n + i] = seg[j - i];
            }
        }
    }
    // 只读三角 -> 读流量；写回全对称矩阵 -> 写流量（n²·4）
    t.wr += (uint64_t)n * (uint64_t)n * 4; t.calls += 1;
}

// 收敛判据：off-diag Frobenius 相对比。**按行条带流式扫描 + 跨条带归约**
static double OffDiagRatio(GmSim& A, UbSim& ub, int n, int R, int64_t anorm2,
                           Traffic& t, uint64_t* scanBytes) {
    const uint64_t b0 = A.t.bytes();
    double off2 = 0.0;
    const int nStrip = (n + R - 1) / R;
    std::vector<float> accR;
    for (int s = 0; s < nStrip; ++s) {
        const int rows = std::min(R, n - s * R);
        A.read(ub.stripA.data(), (size_t)s * R * n, (size_t)rows * n);
        // 条带内归约（对应 ReduceSum / Mul），随后跨条带累加
        accR.assign(rows, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float* row = ub.stripA.data() + (size_t)r * n;
            double s2 = 0.0;
            for (int j = 0; j < n; ++j) s2 += (double)row[j] * (double)row[j];
            int gi = s * R + r;
            double d = (double)row[gi];
            s2 -= d * d;                       // 去掉对角
            accR[r] = (float)s2;
        }
        for (int r = 0; r < rows; ++r) off2 += (double)accR[r];  // 跨条带累加
    }
    if (scanBytes) *scanBytes = A.t.bytes() - b0;
    (void)t;
    return std::sqrt(std::max(off2, 0.0)) / std::sqrt(std::max((double)anorm2, 1e-300));
}

// ---------------------------------------------------------------- 块状 MGS 重正交
// 设计（两阶段，均在 UB 内以 **fp64 工作副本** 完成，gm 只落一次 fp32）：
//   Phase1 跨列面板投影：
//       C = Q_K^T Q_B  —— **跨条带归约**：条带内 Mul+ReduceSum 得部分和，条带间 Add 累加
//       对应 API：Mul(tmp, qK_col, qB_col, rows) -> ReduceSum(dst, tmp, tmpbuf, rows) -> Add(C, C, dst, 1)
//   Phase2 块内 MGS：面板 B 常驻 UB，逐列对块内前列投影 + 归一化
//
// 【为什么面板 B 必须 UB 常驻、且只写回一次】
//   Q 的元素量级 ~1/sqrt(n)（n=256 时约 0.0625），fp32 的 1 ulp ≈ 7.5e-9。
//   跨面板投影量级 ‖Q_K C‖ ~ 4e-8 —— 只有约 5 ulp。若每投影一个先前面板就把
//   Q_B 写回 fp32，则每次写回都重新注入 ~3.7e-9 的绝对舍入，MGS 的收益被吃掉。
//   ★实测：逐面板写回 -> n=256 时 ‖Q^T Q-I‖_F = 3.70e-5（相对无 MGS 仅改善 1.6x）；
//          面板常驻 UB + fp64 暂存、最后写回一次 -> 见 README 表。
static void BlockedMGS(GmSim& Q, int n, int R, int W, uint64_t* mgsBytes) {
    const uint64_t before = Q.t.bytes();
    const int nStrip = (n + R - 1) / R;
    std::vector<float> tmpR(W);
    for (int B = 0; B < n; B += W) {
        const int w = std::min(W, n - B);
        // ---- 载入面板 B 到 UB（fp64 工作副本 P）----
        std::vector<double> P((size_t)n * w, 0.0);
        for (int r = 0; r < n; ++r) {
            Q.read(tmpR.data(), (size_t)r * n + B, w);
            for (int tt = 0; tt < w; ++tt) P[(size_t)r * w + tt] = (double)tmpR[tt];
        }
        // ---- Phase 1: 对每个先前面板 K，流式读 K、跨条带归约得 C，就地更新 P ----
        for (int K = 0; K < B; K += W) {
            const int c = std::min(W, B - K);
            for (int pass = 0; pass < g_mgsPasses; ++pass) {   // "twice is enough"
                std::vector<double> C((size_t)c * w, 0.0);
                for (int s = 0; s < nStrip; ++s) {              // ← 跨条带归约
                    const int rows = std::min(R, n - s * R);
                    std::vector<float> ubK((size_t)rows * c);
                    for (int r = 0; r < rows; ++r)
                        Q.read(ubK.data() + (size_t)r * c, (size_t)(s * R + r) * n + K, c);
                    // C[k][t] += Σ_rows Q_K[r][k] * P[r][t]
                    for (int k = 0; k < c; ++k)
                        for (int tt = 0; tt < w; ++tt) {
                            double a = 0.0;
                            for (int r = 0; r < rows; ++r)
                                a += (double)ubK[(size_t)r * c + k] * P[(size_t)(s * R + r) * w + tt];
                            C[(size_t)k * w + tt] += a;         // 条带间累加
                        }
                }
                // P[:,t] -= Σ_k Q_K[:,k]*C[k][t]，全程 fp64
                for (int s = 0; s < nStrip; ++s) {
                    const int rows = std::min(R, n - s * R);
                    std::vector<float> ubK((size_t)rows * c);
                    for (int r = 0; r < rows; ++r)
                        Q.read(ubK.data() + (size_t)r * c, (size_t)(s * R + r) * n + K, c);
                    for (int r = 0; r < rows; ++r)
                        for (int tt = 0; tt < w; ++tt) {
                            double a = 0.0;
                            for (int k = 0; k < c; ++k)
                                a += (double)ubK[(size_t)r * c + k] * C[(size_t)k * w + tt];
                            P[(size_t)(s * R + r) * w + tt] -= a;
                        }
                }
            }
        }
        // ---- Phase 2: 块内 MGS（面板常驻 UB）----
        for (int tt = 0; tt < w; ++tt) {
            for (int ss2 = 0; ss2 < tt; ++ss2) {
                double dot = 0.0;
                for (int r = 0; r < n; ++r) dot += P[(size_t)r * w + ss2] * P[(size_t)r * w + tt];
                for (int r = 0; r < n; ++r) P[(size_t)r * w + tt] -= dot * P[(size_t)r * w + ss2];
            }
            double nrm2 = 0.0;
            for (int r = 0; r < n; ++r) nrm2 += P[(size_t)r * w + tt] * P[(size_t)r * w + tt];
            const double nrm = std::sqrt(nrm2);
            if (nrm > 0.0) for (int r = 0; r < n; ++r) P[(size_t)r * w + tt] /= nrm;
        }
        // ---- 面板 B 只写回 GM 一次（fp32）----
        for (int r = 0; r < n; ++r) {
            for (int tt = 0; tt < w; ++tt) tmpR[tt] = (float)P[(size_t)r * w + tt];
            Q.write((size_t)r * n + B, tmpR.data(), w);
        }
    }
    if (mgsBytes) *mgsBytes = Q.t.bytes() - before;
}

// ============================================================================
Result EighBlockSingleMatrix(const std::vector<float>& Ain, int n, int uplo,
                             uint32_t ubRows, float tol, int maxSweeps,
                             std::vector<float>& wOut, std::vector<float>& Vout,
                             std::vector<float>* AworkDump, int mgsW = 0,
                             std::vector<float>* Aeff0Out = nullptr) {
    Result R0;
    GmSim A, Q;
    A.resize((size_t)n * n);
    Q.resize((size_t)n * n);

    int R = (int)ubRows;
    if (R <= 0) R = (int)(STRIP_BUDGET_BYTES / ((uint64_t)n * 4));   // 契约 §5.2: R ≈ 15360/n
    if (R < 1) R = 1;
    if (R > n) R = n;
    int W = (mgsW > 0) ? mgsW : (int)(MGS_PANEL_BYTES / ((uint64_t)n * 4));
    W = std::max(8, (W / 8) * 8);
    if (W > n) W = n;
    // ---- ★ UB 预算自适应：本参考实现用 **fp64** MGS 工作副本（n·W·8）+ 条带 ubK(R·W·4），
    //      必须与 2 条 R×n 条带 + 常驻小缓冲一起塞进 184KB，否则模型非法。
    //      先按预算缩 W，再由剩余预算反解 R。.h 用 **fp32** 面板，所以 W 可以更大。
    {
        const int64_t fixed = (int64_t)n * 4 * 3                 // rowP, rowQ, diag
                            + (int64_t)((n + 1) / 2) * 4 * 4     // tt/cc/ss/apq
                            + (int64_t)n * 4;                    // mate
        const int64_t avail = (int64_t)UB_USABLE_BYTES - fixed;
        int64_t panelB = 0, Rfit = 0;
        for (;;) {
            panelB = (int64_t)n * W * 8;
            Rfit = (avail - panelB) / ((int64_t)8 * n + (int64_t)4 * W);
            if (Rfit >= 4 || W <= 8) break;
            W -= 8;
        }
        if (Rfit < 1) Rfit = 1;
        if (Rfit < R) R = (int)Rfit;
        if (R < 1) R = 1;
    }
    R0.usedR = R; R0.usedW = W;      // ★ 必须在缓冲分配**之前**定稿
    // ★ UB 峰值：**全部按字节**累加（与 .h 的缓冲布局一一对应，
    //   另加 MGS 阶段的临时：面板 P + 条带 ubK）。
    uint64_t ubPeakBytes = 0;
    {
        uint64_t b = 0;
        b += (uint64_t)R * n * 4 * 2;                       // stripA + stripQ
        b += (uint64_t)n * 4 * 3;                           // rowA + rowB + d
        b += (uint64_t)((n + 1) / 2) * 4 * 4;               // tt/cc/ss/apq
        b += (uint64_t)n * 4;                               // mate
        b += (uint64_t)n * (uint64_t)W * 8;                 // MGS 面板（fp64）
        b += (uint64_t)R * (uint64_t)W * 4;                 // MGS 条带 ubK
        ubPeakBytes = b;
    }
    R0.ubPeak = ubPeakBytes;
    const int nStrip = (n + R - 1) / R;

    UbSim ub;
    ub.stripA.assign((size_t)R * n, 0.0f);
    ub.stripQ.assign((size_t)R * n, 0.0f);
    ub.rowA.assign(n, 0.0f); ub.rowB.assign(n, 0.0f);
    ub.d.assign(n, 0.0f);
    const int npairMax = (n + 1) / 2;
    ub.ccs.assign(npairMax, 0.0f); ub.sss.assign(npairMax, 0.0f);
    ub.tts.assign(npairMax, 0.0f); ub.apq.assign(npairMax, 0.0f);
    ub.mate.assign(n, -1);
    if (R0.ubPeak > UB_USABLE_BYTES) {
        std::fprintf(stderr, "[warn] UB peak %llu B > %u B budget\n",
                     (unsigned long long)R0.ubPeak, UB_USABLE_BYTES);
    }

    // ---------------- 1) 初始化 Awork（UPLO 单三角 + 对称补全）----------------
    Traffic tInit;
    InitAwork(A, Ain, n, uplo, tInit);
    R0.initBytes = tInit.bytes();
    A.t.merge(tInit);
    for (int i = 0; i < n; ++i) ub.d[i] = A.buf[(size_t)i * n + i];
    // ★ 重建误差的基准是 **A_eff（旋转前）**，不是旋转后的 Awork
    if (Aeff0Out) *Aeff0Out = A.buf;

    // ---------------- 2) Qwork ← I ----------------
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) Q.buf[(size_t)i * n + j] = (i == j) ? 1.0f : 0.0f;
    Q.t.wr += (uint64_t)n * n * 4; Q.t.calls += 1;

    // ---------------- 3) ‖A_eff‖_F²（供相对判据；顺带确认只读三角正确）----------------
    double anorm2 = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            const double v = A.buf[(size_t)i * n + j];
            anorm2 += (i == j) ? v * v : 2.0 * v * v;
        }

    const std::vector<std::vector<Pair>> rounds = RoundRobinRounds(n);

    // ---------------- 4) Jacobi 主循环（按轮并行 / 行条带流式）----------------
    const uint64_t t0 = A.t.bytes();
    int sweeps = 0;
    int64_t rotations = 0;
    float lastRatio = 1e30f;
    bool converged = false;
    for (int sw = 0; sw < maxSweeps; ++sw) {
        uint64_t sb = 0;
        const double ratio = OffDiagRatio(A, ub, n, R, (int64_t)anorm2, A.t, &sb);
        R0.offScanBytes += sb;
        lastRatio = (float)ratio;
        if (ratio <= (double)tol) { converged = true; break; }

        for (size_t ri = 0; ri < rounds.size(); ++ri) {
            const std::vector<Pair>& pr = rounds[ri];
            const int m = (int)pr.size();
            if (m == 0) continue;
            for (int i = 0; i < n; ++i) ub.mate[i] = -1;
            for (int j = 0; j < m; ++j) { ub.mate[pr[j].p] = pr[j].q; ub.mate[pr[j].q] = pr[j].p; }

            // --- 4a) 参数采集：a_pq 跨步小搬运（DataCopyPad 单元素）---
            const uint64_t gBefore = A.t.bytes();
            for (int j = 0; j < m; ++j) {
                const size_t off = (size_t)pr[j].p * n + pr[j].q;
                A.read(&ub.apq[j], off, 1);
            }
            R0.gatherBytes += A.t.bytes() - gBefore;
            R0.gatherBurstBytes += (uint64_t)m * 32;   // 单元素搬运的最小突发粒度(32B)

            // --- 4b) 旋转参数 + UB 常驻对角精确更新（零 GM 流量）---
            for (int j = 0; j < m; ++j) {
                const int p = pr[j].p, q = pr[j].q;
                const float apq = ub.apq[j];
                ComputeRotation(ub.d[p], ub.d[q], apq, ub.tts[j], ub.ccs[j], ub.sss[j]);
                const float t = ub.tts[j];
                ub.d[p] -= t * apq;
                ub.d[q] += t * apq;
            }

            // --- 4c) A 列通道：每个行条带载入一次，处理**本轮全部 n/2 对** ---
            for (int s = 0; s < nStrip; ++s) {
                const int rows = std::min(R, n - s * R);
                A.read(ub.stripA.data(), (size_t)s * R * n, (size_t)rows * n);
                for (int j = 0; j < m; ++j) {
                    const int p = pr[j].p, q = pr[j].q;
                    const float c = ub.ccs[j], sn = ub.sss[j];
                    float* base = ub.stripA.data();
                    for (int r = 0; r < rows; ++r) {
                        float* row = base + (size_t)r * n;
                        const float x = row[p], y = row[q];
                        row[p] = c * x - sn * y;
                        row[q] = sn * x + c * y;
                    }
                }
                A.write((size_t)s * R * n, ub.stripA.data(), (size_t)rows * n);
            }

            // --- 4d) A 行通道：G^T·(AG)，行对 (p,q) 各一次 ---
            for (int j = 0; j < m; ++j) {
                const int p = pr[j].p, q = pr[j].q;
                A.read(ub.rowA.data(), (size_t)p * n, n);
                A.read(ub.rowB.data(), (size_t)q * n, n);
                const float c = ub.ccs[j], sn = ub.sss[j];
                for (int k = 0; k < n; ++k) {
                    const float x = ub.rowA[k], y = ub.rowB[k];
                    ub.rowA[k] = c * x - sn * y;
                    ub.rowB[k] = sn * x + c * y;
                }
                A.write((size_t)p * n, ub.rowA.data(), n);
                A.write((size_t)q * n, ub.rowB.data(), n);
            }

            // --- 4e) Q 列通道：Q ← Q·G（只列通道，无需行通道）---
            for (int s = 0; s < nStrip; ++s) {
                const int rows = std::min(R, n - s * R);
                Q.read(ub.stripQ.data(), (size_t)s * R * n, (size_t)rows * n);
                for (int j = 0; j < m; ++j) {
                    const int p = pr[j].p, q = pr[j].q;
                    const float c = ub.ccs[j], sn = ub.sss[j];
                    for (int r = 0; r < rows; ++r) {
                        float* row = ub.stripQ.data() + (size_t)r * n;
                        const float x = row[p], y = row[q];
                        row[p] = c * x - sn * y;
                        row[q] = sn * x + c * y;
                    }
                }
                Q.write((size_t)s * R * n, ub.stripQ.data(), (size_t)rows * n);
            }
            rotations += m;
        }
        sweeps += 1;
    }
    R0.sweeps = sweeps;
    R0.rotations = rotations;
    R0.converged = converged;
    R0.finalOffRatio = lastRatio;
    // 增量式交叉验证：off² = ‖A_eff‖_F² − Σ d_i²（正交相似不变）
    //   注意：这是 float32 对角值的定点残差，量级 ~1e-6·‖A‖，只能作数量级佐证；
    //   收敛判据本身走 OffDiagRatio 的显式扫描（与 ref/jacobi_ref.py 同语义）。
    {
        double sd2 = 0.0;
        for (int i = 0; i < n; ++i) sd2 += (double)ub.d[i] * (double)ub.d[i];
        R0.incrOffRatio = (float)(std::sqrt(std::max(anorm2 - sd2, 0.0)) / std::sqrt(std::max(anorm2, 1e-300)));
    }
    const uint64_t tJac = A.t.bytes() + Q.t.bytes() - t0;

    // ---------------- 5) ★ 块状 MGS 重正交 Q（契约 §6，不可省）----------------
    if (mgsW != -1) {                    // mgsW == -1 => 消融实验：跳过 MGS
        BlockedMGS(Q, n, R, W, &R0.mgsBytes);
    } else {
        R0.mgsBytes = 0;
    }

    // ---------------- 6) 取对角 → w，非降序排序 + Q 列同步置换，写 V ----------------
    std::vector<float> dv(n);
    for (int i = 0; i < n; ++i) dv[i] = ub.d[i];
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return dv[a] < dv[b]; });

    wOut.assign(n, 0.0f);
    for (int i = 0; i < n; ++i) wOut[i] = dv[ord[i]];
    Vout.assign((size_t)n * n, 0.0f);
    {
        Traffic to;
        std::vector<float> col(n);
        for (int j = 0; j < n; ++j) {
            const int src = ord[j];
            for (int r = 0; r < n; ++r) col[r] = Q.buf[(size_t)r * n + src];  // 读 Qwork 第 src 列
            // V 行主序、**列为特征向量**：V[r][j] = Q[r][ord[j]]（契约 §2）
            for (int r = 0; r < n; ++r) Vout[(size_t)r * n + j] = col[r];
        }
        to.wr += (uint64_t)n * n * 4; to.calls += 1;   // DataCopy UB→GM
        to.rd += (uint64_t)n * n * 4;                  // 读 Qwork
        Q.t.merge(to);
        R0.outputBytes = to.bytes();
        // 顺带写 w
        Q.t.wr += (uint64_t)n * 4;
    }
    (void)tJac;

    R0.gmRead = A.t.rd + Q.t.rd;
    R0.gmWrite = A.t.wr + Q.t.wr;
    R0.dcCalls = A.t.calls + Q.t.calls;
    R0.gmBytes = R0.gmRead + R0.gmWrite;
    if (AworkDump) *AworkDump = A.buf;
    return R0;
}

// ============================================================================
//  对照模型：契约 §5.2 **字面**「对每个列对 (p,q) 流式扫描全部行条带」
//  纯字节计数（不做数值），用于量化该策略的真实流量。
// ============================================================================
static uint64_t PairSerialTraffic(int n, int64_t sweeps) {
    const uint64_t npairs = (uint64_t)n * (uint64_t)(n - 1) / 2;
    // 每对：A 读 n²·4 + A 写 n²·4 + Q 读 n²·4 + Q 写 n²·4 = 16n² 字节
    const uint64_t perPair = 16ull * (uint64_t)n * (uint64_t)n;
    return npairs * (uint64_t)sweeps * perPair;
}

// ============================================================================
int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s n [options]\n", argv[0]); return 2; }
    const int n = std::atoi(argv[1]);
    if (n < 2 || n > 4096) { std::fprintf(stderr, "bad n\n"); return 2; }
    int uplo = 0; float tol = 1e-6f; int maxSweeps = 100; uint32_t ubRows = 0;
    double garbage = 1e30; int mgsW = 0; std::string dump; bool quiet = false;
    bool doPairSerial = false;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&](void) -> std::string { return (i + 1 < argc) ? argv[++i] : std::string(); };
        if (a == "--uplo")      { std::string v = next(); uplo = (v == "U" || v == "u") ? 1 : 0; }
        else if (a == "--tol")  tol = (float)std::atof(next().c_str());
        else if (a == "--maxsweeps") maxSweeps = std::atoi(next().c_str());
        else if (a == "--ubrows")    ubRows = (uint32_t)std::atoi(next().c_str());
        else if (a == "--garbage")   garbage = std::atof(next().c_str());
        else if (a == "--mgs-w")     mgsW = std::atoi(next().c_str());
        else if (a == "--dump")      dump = next();
        else if (a == "--no-mgs")    mgsW = -1;
        else if (a == "--mgs-passes") g_mgsPasses = std::atoi(next().c_str());
        else if (a == "--pairavise-model") doPairSerial = true;
        else if (a == "--quiet")     quiet = true;
    }

    // ---- 造数据：A_eff 随机对称；**未选中三角注入垃圾**（默认 1e30）----
    std::vector<float> Ain((size_t)n * n, 0.0f);
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    auto rnd = [&](void) -> float {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        return (float)((int32_t)(seed >> 40)) / 8388608.0f;   // ~[-1,1)
    };
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const bool sel = (uplo == 0) ? (j <= i) : (j >= i);
            Ain[(size_t)i * n + j] = sel ? rnd() : (float)garbage;
        }

    std::vector<float> w, V, Awork, Aeff0;
    const double t0 = (double)std::clock() / CLOCKS_PER_SEC;
    Result r = EighBlockSingleMatrix(Ain, n, uplo, ubRows, tol, maxSweeps, w, V, &Awork, mgsW, &Aeff0);
    r.wallSec = (double)std::clock() / CLOCKS_PER_SEC - t0;

    // ---- 指标：正交性 / 重构误差（fp64 度量）----
    auto orth = [&](void) {
        double s = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double g = 0.0;
                for (int k = 0; k < n; ++k) g += (double)V[(size_t)k * n + i] * (double)V[(size_t)k * n + j];
                const double d = g - (i == j ? 1.0 : 0.0);
                s += d * d;
            }
        return std::sqrt(s);
    };
    auto recon = [&](void) {
        double na = 0.0, nr = 0.0;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) {
                double qlq = 0.0;
                for (int k = 0; k < n; ++k)
                    qlq += (double)V[(size_t)i * n + k] * (double)w[k] * (double)V[(size_t)j * n + k];
                const double e = (double)Aeff0[(size_t)i * n + j] - qlq;   // ★ 对旋转前的 A_eff
                nr += e * e;
                na += (double)Aeff0[(size_t)i * n + j] * (double)Aeff0[(size_t)i * n + j];
            }
        return std::sqrt(nr) / std::sqrt(std::max(na, 1e-300));
    };
    // 附带：A_end 是否已对角化（off-diag 相对 Frobenius）
    double aendOff = 0.0, aendTot = 0.0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            const double v = (double)Awork[(size_t)i * n + j];
            aendTot += v * v;
            if (i != j) aendOff += v * v;
        }
    const double aendRatio = std::sqrt(aendOff) / std::sqrt(std::max(aendTot, 1e-300));
    const double orthE = orth(), recE = recon();

    const int R = (ubRows > 0) ? std::min<int>(ubRows, n)
                              : std::max(1, std::min<int>(n, (int)(STRIP_BUDGET_BYTES / ((uint64_t)n * 4))));
    // 解析式 DataCopy issue 计数（真机形态：一条 DataCopy 用 blockCount 覆盖整个条带/行块）
    const uint64_t npairs = (uint64_t)n * (uint64_t)(n - 1) / 2;
    const int nStripR = (R > 0) ? (n + R - 1) / R : 1;
    const uint64_t issueJac = (uint64_t)(n - 1) * (uint64_t)r.sweeps *
                              (uint64_t)(2 * nStripR * 2 /*A列:in+out*/ + 2 * (n / 2) * 2 /*A行*/ +
                                         2 * nStripR * 2 /*Q列*/ + (uint64_t)(n / 2) /*gather*/ + 1);
    std::printf("DataCopy issue(解析式,真机形态) ≈ %llu 次\n", (unsigned long long)issueJac);
    std::printf("  [sim 计数 %llu 次为按行模拟产物，非真机 issue 数]\n", (unsigned long long)r.dcCalls);

    std::printf("=== W2 GM-blocked eigh (pure C++ equivalent) ===\n");
    std::printf("n=%d uplo=%c tol=%g maxSweeps=%d  usedR=%d  usedW=%d\n",
                n, uplo ? 'U' : 'L', tol, maxSweeps, r.usedR, r.usedW);
    std::printf("garbage(in unselected triangle) = %g\n", garbage);
    std::printf("outSweeps        = %d   (converged=%s)\n", r.sweeps, r.converged ? "yes" : "NO");
    std::printf("outRotations     = %lld   (= sweeps * n(n-1)/2 = %llu * %d = %llu)\n",
                (long long)r.rotations, (unsigned long long)npairs, r.sweeps,
                (unsigned long long)(npairs * (uint64_t)r.sweeps));
    std::printf("outGmBytes       = %llu B  (%.3f GB)   [读 %llu + 写 %llu]\n",
                (unsigned long long)r.gmBytes, (double)r.gmBytes / 1e9,
                (unsigned long long)r.gmRead, (unsigned long long)r.gmWrite);
    std::printf("  DataCopy 调用数 = %llu\n", (unsigned long long)r.dcCalls);
    std::printf("  其中 a_pq 采集  = %llu B (payload) / %llu B (按 32B 突发上界)\n",
                (unsigned long long)r.gatherBytes, (unsigned long long)r.gatherBurstBytes);
    std::printf("  其中 MGS        = %llu B (%.2f%% of total)\n",
                (unsigned long long)r.mgsBytes, 100.0 * r.mgsBytes / (double)std::max<uint64_t>(r.gmBytes, 1));
    std::printf("  其中 初始化读取  = %llu B ; 输出写 V/w = %llu B\n",
                (unsigned long long)r.initBytes, (unsigned long long)r.outputBytes);
    std::printf("UB peak (model)  = %llu B / %u B budget\n",
                (unsigned long long)r.ubPeak, UB_USABLE_BYTES);
    std::printf("finalOffRatio    = %.3e  (incremental cross-check = %.3e)\n",
                r.finalOffRatio, r.incrOffRatio);
    std::printf("A_end offdiag/||A|| = %.3e   (对角化自检)\n", aendRatio);
    std::printf("orth  ||Q^T Q-I||_F = %.3e   (PASS<=1e-4: %s)\n", orthE, orthE <= 1e-4 ? "YES" : "NO");
    std::printf("recon ||A-QLQ^T||/||A|| = %.3e   (PASS<=1e-4: %s)\n", recE, recE <= 1e-4 ? "YES" : "NO");
    std::printf("cpu wall = %.3f s  [CPU 墙钟，仅供相对比较，非真机性能]\n", r.wallSec);

    if (doPairSerial) {
        const uint64_t ps = PairSerialTraffic(n, r.sweeps);
        std::printf("[contra] 契约 §5.2 字面对每对扫描全部行条带: %.3f GB (%.1fx round-parallel)\n",
                    (double)ps / 1e9, (double)ps / (double)std::max<uint64_t>(r.gmBytes, 1));
    }
    if (!quiet) {
        std::printf("[analytical] 24*n^2*(n-1)*sweeps = %.3f GB ; measured/n²(n-1)sweeps = %.2f\n",
                    24.0 * (double)n * n * (n - 1) * r.sweeps / 1e9,
                    (double)r.gmBytes / ((double)n * n * (n - 1) * std::max(r.sweeps, 1)));
    }

    if (!dump.empty()) {
        FILE* f = std::fopen(dump.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "cannot open %s\n", dump.c_str()); return 3; }
        int32_t hdr[2] = { (int32_t)n, (int32_t)uplo };
        std::fwrite(hdr, sizeof(int32_t), 2, f);
        std::fwrite(w.data(), sizeof(float), (size_t)n, f);
        std::fwrite(V.data(), sizeof(float), (size_t)n * n, f);
        std::fwrite(Awork.data(), sizeof(float), (size_t)n * n, f);
        std::fwrite(Aeff0.data(), sizeof(float), (size_t)n * n, f);
        std::fclose(f);
    }
    return (orthE <= 1e-4 && recE <= 1e-4 && r.converged) ? 0 : 1;
}
