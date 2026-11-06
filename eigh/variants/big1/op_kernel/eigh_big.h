// =============================================================================
// eigh_big.h  --  [w521] M1 / P1: blocked symmetric tridiagonalisation (n > 128)
//
// 唯一真源：work\w521\proto_full.py 的 sytrd_blocked()（f64 下 S1 已证到 1e-15）。
// 契约摘录（正文以 proto_full.py 顶部块为准）：
//
// C1  Q = H_1...H_nb = I - V T V^T，T **上三角**，diag(T) = +tau，
//     T[0:j, j] = -tau_j * (T[0:j, 0:j] g2)，g2 = Vp[0:j]^T v_full。
// C2  [FIX] 对称归约：第 k 个反射子的**隐式单位元在第 k+1 行**（不是 DLAHR2 的 k 行）。
// C3  tau 是 larfg 的返回值：H = I - tau v v^T，v 首元 1（隐式）。
// C6  [FIX] 面板末尾部更新必须**矩形**（不能只对 A22 做 rank-2k）：
//     R = Mpre[c:, c2:]，Vc = V[c:, c:c2]，Vcs = V[c2:, c:c2]
//     L = Vc^T R，Y = Mpre[c:, c:] Vc，G = Vc^T Y
//     Rg = R - Vc (Tt L) - Y (Tp Vcs^T) + Vc (Tt (G (Tp Vcs^T)))，Tt = Tp^T
// C7  列定稿：写完反射子立刻把该列写成 (alpha, beta, 0, 0, ...)（真实值，不是 V 尾巴）。
// C8  进 D&C 前所有非对角必须非负（MakeNonNegative，本文件实现 + A4 断言）。
//
// 精度（F32_REPORT 表 2）：f32 存/算即可（真实 12 例 S4 = 0.2148 <= 0.4）；
// 世俗方程必须 f64/DD（P2）。EIGH_BIG_DD_SYTRD=1 把 C6 乘积升 f64/DD（0.1464）。
//
// GM 操作数一律紧凑（A 的行 stride 恒等于 k；转置时等于 m），B 只靠 ldB 描述。
// 设备侧只用 4 参 SetOrgShape(orgM, orgN, A行stride, B行stride)（仓库内 12/12 的
//   op_kernel/linalg_eigh.cpp:7217 就是这个用法），不引入新语义；C 恒紧凑。
//
// cube 调用数（A6 的执行依据）：每列 1 次 matvec + 每面板 10 次矩形更新 GEMM
//   calls = (n-2) + 13 * ceil((n-2)/bs)   // 13 = 1 Vp^T + 10 次 C6 + 2 次转置(A^T/写回)
//   n=200: 198 + 70 = 268      n=256: 254 + 80 = 334
//   !! 这比 w520 预算表的 114 高得多（那张表假设 matvec 可批量，算法做不到），
//   已按同一口径在 F32_REPORT 更正为"sytrd cube 段约 270 次调用"。
//
// 运行时断言（编译进 kernel；hostsim 下失败即停，真机 EIGH_BIG_ASSERT=0 关掉）：
//   A1 C2 单位元在第 k+1 行          A2 C6 尾部块严格对称（抽样）
//   A3 C1 Tp 彻底上三角              A4 C8 归约后所有 e >= 0
//   A5 烘焙 32x32 黄金例（P2 落地）  A6 cube 调用数落在上面的公式区间（hostsim）
// =============================================================================
#pragma once

// int64_t / uint32_t / size_t：真机由 SDK 头（<cstdint>）提供。用 __has_include 兜住
//   “设备编译环境没有标准库”的情况 —— 87fc0c49 在 eigh_big_sec.h 上抓到的第 2 条就是
//   裸 #include <cstdint>：-nostdinc++ 下直接 fatal error，而本地 g++ 永远绿。
#if defined(__has_include)
#  if __has_include(<cstdint>)
#    include <cstdint>
#  endif
#endif

// TCubeTiling：真机/框架由 kernel_tiling/kernel_tiling.h 提供，hostsim 由
// tools/hostsim/kernel_tiling/kernel_tiling.h 提供（-I SHIM 即可解析）。
#if __has_include("kernel_tiling/kernel_tiling.h")
#include "kernel_tiling/kernel_tiling.h"
#elif __has_include("tiling/kernel_tiling.h")
#include "tiling/kernel_tiling.h"
#else
namespace AscendC {
namespace tiling {
struct TCubeTiling {
    int32_t usedCoreNum = 0;
    int32_t M = 0, N = 0, Ka = 0, Kb = 0;
    int32_t singleCoreM = 0, singleCoreN = 0, singleCoreK = 0;
    int32_t baseM = 0, baseN = 0, baseK = 0;
    int32_t stepM = 0, stepN = 0, stepKa = 0, stepKb = 0;
    int32_t depthA1 = 0, depthB1 = 0;
    int32_t isBias = 0, transLength = 0, iterateOrder = 0;
    int32_t shareMode = 0, shareL1Size = 0, shareL0CSize = 0, shareUbSize = 0;
    int32_t batchM = 0, batchN = 0, batchK = 0, singleBatchM = 0, singleBatchN = 0;
    int32_t mBaseTail = 0, nBaseTail = 0, kAligned = 0;
};
}  // namespace tiling
}  // namespace AscendC
#endif

#if defined(EIGH_BIG_HOSTSIM) || !defined(__DAV_C220_VEC__)
#ifndef EIGH_BIG_ASSERT
#define EIGH_BIG_ASSERT 1
#endif
#else
#ifndef EIGH_BIG_ASSERT
#define EIGH_BIG_ASSERT 0
#endif
#endif

#if EIGH_BIG_ASSERT
#if defined(EIGH_BIG_HOSTSIM) && !defined(__DAV_C220_VEC__)
// hostsim 出口走 kernel_operator.h 的 EighHostFail（内部 printf+abort）。**本文件里不许出现
//   std:: / printf**：lint_device 扫的是文本而不是预处理分支，写在这里就是 ERROR 4 条。
#define EIGH_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            AscendC::EighHostFail(__LINE__, #cond);                                 \
        }                                                                           \
    } while (0)
#else
#define EIGH_CHECK(cond)                                                            \
    do {                                                                            \
        if (!(cond)) {                                                              \
            AscendC::PRINTF("EIGH_BIG ASSERT FAIL line %d: %s\n", __LINE__, #cond);  \
            for (volatile int _spin = 0;; ++_spin) {                                \
                (void)_spin;                                                        \
            }                                                                       \
        }                                                                           \
    } while (0)
#endif
#else
#define EIGH_CHECK(cond) ((void)0)
#endif

namespace eighb {
#if EIGH_BIG_PROFILE
extern int gProfStage;
extern long long gProfCnt[16];
#endif

// 集成约定：同一 TU 里只允许一份 kBS。本文件先定义并打标记，P2 头文件里的 kBS 必须
// 用 #ifndef EIGH_KBS_DEFINED 包起来（W522 集成契约 §5）。
#ifndef EIGH_KBS_DEFINED
#define EIGH_KBS_DEFINED 1
#endif
constexpr int64_t kBS = 32;      // 面板宽度（f64 已证 bs 无关；parent 裁决 32）
constexpr int64_t kMaxN = 256;

#ifndef EIGH_BIG_DD_SYTRD
#define EIGH_BIG_DD_SYTRD 0
#endif

// --------------------------------------------------------------------------- GM
// [w521] 标量 GM 记账：真机 GetValue/SetValue = 14.39 ns/次（w492 实测），比一次 DMA 贵
// 三个数量级。所以内核计算路径上**不允许**出现标量 GM 循环；这里把它们数出来，
// 让预算表变成可执行断言（A7）。hostsim 下 GmF::Get/Set 计数，真机下这些调用本身就等于自伤。
// [w522] 阶段级标量剖析（默认关，-DEIGH_BIG_PROFILE=1 打开）。
//   只为了回答"568 881 次 UB 标量到底花在哪一段"；macro=0 时两个宏完全消失。
#ifndef EIGH_BIG_PROFILE
#define EIGH_BIG_PROFILE 0
#endif
#if EIGH_BIG_PROFILE
#define EIGH_PROF_N 16
#define EIGH_PROF_TICK() (++::eighb::gProfCnt[::eighb::gProfStage])
#define EIGH_PROF_AT(k) (::eighb::gProfStage = (k))
#else
#define EIGH_PROF_TICK() ((void)0)
#define EIGH_PROF_AT(k) ((void)0)
#endif

#if defined(EIGH_BIG_HOSTSIM)
inline long long& HsScalarGmGet() { static long long v = 0; return v; }
inline long long& HsScalarGmSet() { static long long v = 0; return v; }
#define EIGH_SCALAR_GET(len)  (HsScalarGmGet() += (long long)(len))
#define EIGH_SCALAR_SET(len)  (HsScalarGmSet() += (long long)(len))
#else
#define EIGH_SCALAR_GET(len)  ((void)0)
#define EIGH_SCALAR_SET(len)  ((void)0)
#endif

struct GmF {
    AscendC::GlobalTensor<float> g;
    __gm__ float* base = nullptr;   // GEMM 操作数要用裸指针（设备上没有 GlobalTensor::GetPtr）
    __aicore__ inline void Bind(__gm__ float* b, int64_t off, int64_t len) {
        base = b + off;
        g.SetGlobalBuffer(base, len);
    }
    __aicore__ inline float Get(int64_t i) const { EIGH_SCALAR_GET(1); return g.GetValue(i); }
    __aicore__ inline void Set(int64_t i, float v) { EIGH_SCALAR_SET(1); g.SetValue(i, v); }
};

// --------------------------------------------------------------------------- GEMM 单入口
// 后端 0 = matmul::MatmulImpl；调用序列与真机 12/12 背书的胶水（w492/pkg2 L7473-7507）一致。
//   A（M x K，紧凑，行 stride = k）；trA=true 时 A 以 K x M 存放（行 stride = m）。
//   trB=false：B 存 K x N（行 stride ldB >= N）；trB=true：B 存 N x K（ldB >= K）。
//   C 必须是紧凑 M x N 块（CUBE_AIV/w486）。
template <typename MMT>
struct EighGemm {
    MMT mm;
    bool ready = false;
    long long calls = 0;
    AscendC::TPipe* ubPipe = nullptr;   // SytrdBlocked 内部自建 UB 舞台用（对外签名不变）

    __aicore__ inline void Init(const AscendC::tiling::TCubeTiling* ct, AscendC::TPipe* pipe) {
        ubPipe = pipe;
        if (ct != nullptr && ct->singleCoreM > 0 && ct->singleCoreN > 0 && ct->singleCoreK > 0) {
            mm.Init(ct, pipe);
            mm.SetHF32(false, 0);   // HF32 (6.9e-4) 必须关
            ready = true;
        }
    }
    // acc=true ⇒ C += A·B（IterateAll 的开累加模式；回代用它省一半搬运）
    // [w522] ldA：A 的行 stride（0 = 紧凑：trA ? m : k）。**子矩阵可以直接当操作数**，
    //   不必再拷成紧凑块 —— 这是把 sytrd 的标量搬运打到 0 的关键（见文件头 A7）。
    //   [w522] **没有 ldC**：C 恒紧凑，行 stride = n_arg（真机 4 参 SetOrgShape 只描述
    //   A/B 的行 stride，C 的 stride 恒为 orgN；hostsim 两份替身同语义）。
    //   ⇒ **不能**用 "把 n_arg 放宽到目标矩阵的行 stride" 来把结果写进大矩阵子块：
    //   n_arg = 行 stride 会让 C 每行多写若干列、踩掉下一行开头（V 面板块实测
    //   res 1e-6 → 0.73）；n_arg = 剩余列数又会让行距错位（res → 0.97）。
    //   正确做法是**先写紧凑临时区，再按目标行 stride 分块 DMA**（见 V 面板块那段）。
    __aicore__ inline void Mul(__gm__ float* Ag, bool trA,
                               __gm__ float* Bg, int64_t ldB, bool trB,
                               __gm__ float* Cg, int64_t m, int64_t n, int64_t k,
                               bool acc = false, int64_t ldA = 0) {
        EIGH_CHECK(ready && "EighGemm::Init got no usable cubeTiling");
        EIGH_CHECK(m > 0 && n > 0 && k > 0);
        EIGH_CHECK(trB ? (ldB >= k) : (ldB >= n));
        EIGH_CHECK(ldA == 0 || (trA ? (ldA >= m) : (ldA >= k)));
        if (!ready) return;
        const int64_t ka = (ldA > 0) ? ldA : (trA ? m : k);
        AscendC::GlobalTensor<float> gA, gB, gC;
        gA.SetGlobalBuffer(Ag, (trA ? k * ka : m * ka) + 1);
        gB.SetGlobalBuffer(Bg, (trB ? n * ldB : k * ldB) + 1);
        gC.SetGlobalBuffer(Cg, (m - 1) * n + n + 1);
        mm.SetSingleShape(m, n, k);
        // 4 参 = (orgM, orgN, A 的行 stride, B 的行 stride)。第 3/4 参是 **leading dim**，
        // 不是 K 维 —— 依据是本仓库真机 12/12 的 op_kernel/linalg_eigh.cpp:7217
        //   SetOrgShape(kDim, kDim, kBigK, kDim)  // A 行 stride = kBigK，B 行 stride = kDim
        // 真机签名 (orgM, orgN, orgKa, orgKb=-1, orgKc=-1) ≥4 参可编；hostsim 两份替身
        //   （kernel_operator.h 与 lib/matmul/matmul_intf.h）都是 4 参 ⇒ 两边同时满足。
        mm.SetOrgShape(m, n, ka, ldB);
        mm.SetTensorA(gA, trA);
        mm.SetTensorB(gB, trB);
        mm.IterateAll(gC, acc);
        ++calls;
    }
};

// ---------------------------------------------------------------------------
// [w522] UB 舞台 + DMA —— A7（GM 标量次数）归零的物理基础。
//
// **文件头规则（parent 2026-10-31 裁决，写进代码不许忘）**：
//     所有新增代码必须把「标量访问次数」当成一等指标报出来，目标是 0。
// 依据是本轮四条腿的死因表：
//     基线 n=256      665 606 次 GetValue/SetValue   ⇒  9.6 ms
//     sytrd v1        879 684 次 GM 标量访问          ⇒ 12.7 ms
//     世俗方程        165 条算符/项（DD 展开）        ⇒ 25~48 ms
//     回代（已改好）          0 次                   ⇒ 35 µs   ← 唯一达标
// 不是巧合：真机 GM 标量 14.39 ns/次，一次几百字节的 DMA 只要 ~0.1 µs。
// **GM 一律 DMA，逐列小向量一律住 UB。** A7 断言把这条规则变成可执行检查。
// ---------------------------------------------------------------------------
// GM<->UB 行块高度。@ n=256 必须 ≤16：SytrdUb 34 304 + 回代 UB 22 912 = 57 216 floats
//   > 192 KB/4 = 49 152 ⇒ 一个 TPipe 里两段相加就超限（hostsim 实测 228 864 B）。kChunk=16
//   正好把它压到 196 096 B。dlarft 重写后 oBlk/oVm/oChunk2 都消失，这里可以再调回去。
constexpr int64_t kChunk = 16;
constexpr inline int64_t Ruf8(int64_t x) { return (x + 7) & ~(int64_t)7; }   // 32B 对齐行宽

struct SytrdUb {
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
    AscendC::LocalTensor<float> t;
    int64_t oCol, oVfull, oT, oTcm, oGuw, oVm, oTmp, oBlk, oScr, oRed, oChunk, oChunk2, oDe,
            oStage, ldStage, total;

    __aicore__ inline void InitLayout(int64_t n) {
        int64_t o = 0;
        ldStage = Ruf8(n);
        oCol    = o;  o += Ruf8(n);             // 当前列（8 的倍数 ⇒ 32B 对齐）
        oVfull  = o;  o += Ruf8(n);             // v_full
        oT      = o;  o += kBS * kBS;           // 本面板 T（行主序，stride kBS）
        oGuw    = o;  o += 3 * kBS;             // u / w / g2
        oVm     = o;  o += kBS * kBS;           // oVm[j*kBS+q] = Vp[q][j] = V[c+j][c+q]
        oTmp    = o;  o += Ruf8(kBS);           // g
        oBlk    = o;  o += Ruf8(kBS * n);       // AV/Vp 的 [:, :j] 列块（连续 j*m 个）
        oScr    = o;  o += Ruf8(n);             // UbDot 的乘积暂存
        oRed    = o;  o += 64;                  // UbDot 的重复内归约结果
        oChunk  = o;  o += kChunk * ldStage;    // C6 合并行块
        oChunk2 = o;  o += kChunk * ldStage;    // C6 合并行块（Acc）
        oDe     = o;  o += 3 * n;               // d / e / tau 累加器
        oStage  = o;  o += ldStage;             // 建单位阵的中转行
        total   = o;
    }
    __aicore__ inline void Init(AscendC::TPipe* pipe, int64_t n) {
        InitLayout(n);
        EIGH_CHECK(total * 4 <= 196608 && "UB 192KB 超限");
        if (pipe != nullptr) pipe->InitBuffer(buf, (size_t)(total * sizeof(float)));
        t = buf.template Get<float>();
    }
    __aicore__ inline float G(int64_t i) const { EIGH_PROF_TICK(); return t.GetValue(i); }
    __aicore__ inline void S(int64_t i, float v) { EIGH_PROF_TICK(); t.SetValue(i, v); }
};

// GM -> UB：rows 行 x cols 列，源行 stride = ldGm，UB 侧行 stride = ldUb（32B 对齐）
__aicore__ inline void DmaIn(SytrdUb& ub, int64_t ubOff, int64_t ldUb,
                             __gm__ const float* g, int64_t rows, int64_t cols, int64_t ldGm) {
    if (rows <= 0 || cols <= 0) return;
    AscendC::GlobalTensor<float> gt;
    gt.SetGlobalBuffer(const_cast<__gm__ float*>(g), rows * ldGm + 1);
    AscendC::DataCopyExtParams cp((uint16_t)rows, (uint32_t)(cols * 4),
                                  (uint32_t)((ldGm - cols) * 4),
                                  (uint32_t)((ldUb - cols) * 4 / 32), 0);
    AscendC::DataCopyPad(ub.t[ubOff], gt, cp, AscendC::DataCopyPadExtParams<float>());
}
// UB -> GM
__aicore__ inline void DmaOut(__gm__ float* g, SytrdUb& ub, int64_t ubOff, int64_t ldUb,
                              int64_t rows, int64_t cols, int64_t ldGm) {
    if (rows <= 0 || cols <= 0) return;
    AscendC::GlobalTensor<float> gt;
    gt.SetGlobalBuffer(g, rows * ldGm + 1);
    AscendC::DataCopyExtParams cp((uint16_t)rows, (uint32_t)(cols * 4),
                                  (uint32_t)((ldUb - cols) * 4 / 32),
                                  (uint32_t)((ldGm - cols) * 4), 0);
    AscendC::DataCopyPad(gt, ub.t[ubOff], cp);
}
__aicore__ inline void DmaLinIn(SytrdUb& ub, int64_t ubOff, __gm__ const float* g, int64_t count) {
    DmaIn(ub, ubOff, Ruf8(count), g, 1, count, count);
}
__aicore__ inline void DmaLinOut(__gm__ float* g, SytrdUb& ub, int64_t ubOff, int64_t count) {
    DmaOut(g, ub, ubOff, Ruf8(count), 1, count, count);
}

// --------------------------------------------------------------------------- larfg (C3)
struct LarfgOut {
    float beta;
    float tau;
};

__aicore__ inline float UbDot(SytrdUb& ub, int64_t aOff, int64_t bOff, int64_t len);

// 与 proto_full.larfg 逐字对应；x[off .. off+len] 在 UB 上（GM 标量 0 次）。
// [w522] 范数与缩放都改成向量原语：len 次标量读 → 1 次 Mul+WholeReduceSum，
//   len 次读+写 → 1 次 Muls。n=200 实测该段标量 59 895 → 约 2 000。
__aicore__ inline LarfgOut LarfgUb(float y0, SytrdUb& ub, int64_t off, int64_t len) {
    EIGH_PROF_AT(1);
    // 向量化：nrm2 = Σ x_i^2（一次 Mul + WholeReduceSum，标量只剩归约结果的 ceil(len/64) 次读）
    const float nrm2 = UbDot(ub, off + 1, off + 1, len);
    LarfgOut r;
    if (nrm2 == 0.0f) {
        r.beta = y0;
        r.tau = 0.0f;
        ub.S(off, 1.0f);
        if (len > 0) AscendC::Duplicate(ub.t[off + 1], 0.0f, (uint32_t)len);
        return r;
    }
    const float nrm = sqrt(nrm2);
    const float h = sqrt(y0 * y0 + nrm2);
    const float beta = (y0 < 0.0f) ? h : ((y0 > 0.0f) ? -h : -nrm);
    r.tau = (beta - y0) / beta;
    const float scale = 1.0f / (y0 - beta);
    ub.S(off, 1.0f);
    if (len > 0) AscendC::Muls(ub.t[off + 1], ub.t[off + 1], scale, (uint32_t)len);
    r.beta = beta;
    return r;
}

// --------------------------------------------------------------------------- C8
// proto_full.py L47-48：T = S T' S，s_0 = 1，s_{i+1} = s_i * sign(e_i) ⇒ e' = |e|、d'_i = s_i d_i。
// **前缀符号**，不是 DLAHR2 那套（P1 首次跑 S1=0.31 就是它）。
__aicore__ inline void MakeNonNegativeUb(SytrdUb& ub, int64_t n) {
    float s = 1.0f;
    for (int64_t k = 0; k < n; ++k) {
        ub.S(ub.oDe + k, s * ub.G(ub.oDe + k));
        if (k < n - 1) {
            const float ek = ub.G(ub.oDe + n + k);
            ub.S(ub.oDe + n + k, fabs(ek));
            if (ek < 0.0f) s = -s;
        }
    }
}

// --------------------------------------------------------------------------- 布局
//   A        n*n      工作矩阵（面板结束时**就地**更新尾部块；面板列不再写 A）
//   Mcols    n*n      面板起点 A[c:,c:] 的**列主序**副本（= Mprev^T 的行主序），m*m 紧凑
//                     每面板 1 次 cube 转置得到 —— 取代 v1 的 O(m^2) 标量快照
//   V        n*n      归约反射子（行主序 V[k+1:,k]=v_k），P2 回代用
//   I        n*n      单位阵（只给 cube 转置当 B；Init 时 DMA n 次建好）
//   Vp       kBS*n    本面板 v_full，列主序（Vp[j*m+i]）
//   AV       kBS*n    Mprev*Vp，列主序
//   Tp       P*kBS*kBS  真契约 T（diag=+tau），p=c/kBS —— P2 回代 useTp 直接吃，偏移不变
//   TpN      P*kBS*kBS  C6 工作矩阵 -Tp（放 slice 末尾，不动上面任何偏移）
//   d,e,tau  n
//   small    SmallFloats(n)：L/P/Q'/GQ/Pq'/Y/G/Acc
constexpr inline int64_t PanelCount(int64_t n) { return (n + kBS - 1) / kBS; }

// 4*b*mr + m*b + b*b + m*mr + 64（mr <= n）
constexpr inline int64_t SmallFloats(int64_t n) {
    return 4 * kBS * n + n * kBS + kBS * kBS + n * n + 64;
}
constexpr inline int64_t BigSliceFloats(int64_t n) {
    return 4 * n * n + 2 * kBS * n + 2 * PanelCount(n) * kBS * kBS + 3 * n + SmallFloats(n);
}

struct BigLayout {
    int64_t n, P, offA, offMcols, offV, offI, offVp, offAV, offTp, offD, offE, offTau,
            offSmall, offTpN, offVpan, total;
    __aicore__ inline void Init(int64_t nn) {
        n = nn;
        P = PanelCount(n);
        int64_t o = 0;
        offA     = o;  o += n * n;
        offMcols = o;  o += n * n;
        offV     = o;  o += n * n;
        offI     = o;  o += n * n;
        offVp    = o;  o += kBS * n;
        offAV    = o;  o += kBS * n;
        offTp    = o;  o += P * kBS * kBS;
        offD     = o;  o += n;
        offE     = o;  o += n;
        offTau   = o;  o += n;
        offSmall = o;  o += SmallFloats(n);
        offTpN   = o;  o += P * kBS * kBS;
        offVpan  = o;  o += kBS * n;       // Vp^T 的紧凑落点（m x Ruf8(b)，m 可到 n）
        total    = o;
    }
};

// small 内部（GEMM 操作数/结果，全部紧凑，行 stride 显式）
struct Small {
    int64_t oL, oP, oGQ, oPq, oY, oG, oAcc, total;
    __aicore__ inline void Init(int64_t b, int64_t m, int64_t mr) {
        int64_t o = 0;
        oL   = o;  o += b * mr;       // L  = Vc^T R              (b x mr) stride mr
        oP   = o;  o += b * mr;       // P' = TpN^T L             (b x mr) stride mr
        oGQ  = o;  o += b * mr;       // GQ = G Q'                (b x mr) stride mr
        oPq  = o;  o += b * mr;       // Pq'= TpN^T (G Q')        (b x mr) stride mr
        oY   = o;  o += m * b;        // Y  = Mprev Vc            (m x b)  stride b
        oG   = o;  o += b * b;        // G  = Vc^T Y              (b x b)  stride b
        oAcc = o;  o += m * mr;       // Acc（C6 合并）           (m x mr) stride mr
        total = o;
    }
};

struct SytrdBuffers {
    GmF A, Mcols, V, I, Vp, AV, Tp, TpN, d, e, tau, small, Vpan;
    __gm__ float* ws = nullptr;
    int64_t offTp = 0, offTpN = 0;
    __aicore__ inline void BindAll(__gm__ float* w, const BigLayout& lay) {
        ws = w;
        offTp = lay.offTp;
        offTpN = lay.offTpN;
        const int64_t n = lay.n;
        A.Bind(w, lay.offA, n * n);
        Mcols.Bind(w, lay.offMcols, n * n);
        V.Bind(w, lay.offV, n * n);
        I.Bind(w, lay.offI, n * n);
        Vp.Bind(w, lay.offVp, kBS * n);
        AV.Bind(w, lay.offAV, kBS * n);
        Tp.Bind(w, lay.offTp, kBS * kBS);
        TpN.Bind(w, lay.offTpN, kBS * kBS);
        d.Bind(w, lay.offD, n);
        e.Bind(w, lay.offE, n);
        tau.Bind(w, lay.offTau, n);
        small.Bind(w, lay.offSmall, SmallFloats(n));
        Vpan.Bind(w, lay.offVpan, kBS * n);
    }
};

// --------------------------------------------------------------------------- I_n（一次）
__aicore__ inline void BuildIdentity(SytrdUb& ub, GmF& Ig, int64_t n) {
    for (int64_t i = 0; i < n; ++i) ub.S(ub.oStage + i, 0.0f);
    for (int64_t i = 0; i < n; ++i) {
        ub.S(ub.oStage + i, 1.0f);
        DmaLinOut(Ig.base + i * n, ub, ub.oStage, n);
        ub.S(ub.oStage + i, 0.0f);
    }
}

// --------------------------------------------------------------------------- UB 小工具
// 点积：Mul 到 oScr（只读 len 个元素，不碰 pad）-> WholeReduceSum 整重复 + 尾重复位掩码
constexpr int64_t kLane = 64;
__aicore__ inline float UbDot(SytrdUb& ub, int64_t aOff, int64_t bOff, int64_t len) {
    if (len <= 0) return 0.0f;
    const int64_t nfull = len / kLane;
    const int64_t tail = len % kLane;
    AscendC::Mul(ub.t[ub.oScr], ub.t[aOff], ub.t[bOff], (uint32_t)len);
    float s = 0.0f;
    if (nfull > 0) {
        AscendC::WholeReduceSum(ub.t[ub.oRed], ub.t[ub.oScr], (int32_t)kLane, (int32_t)nfull,
                                1, 1, 8);
        for (int64_t i = 0; i < nfull; ++i) s += ub.G(ub.oRed + i);
    }
    if (tail > 0) {
        uint64_t mask[1] = {(uint64_t)((1ULL << tail) - 1ULL)};
        AscendC::WholeReduceSum(ub.t[ub.oRed], ub.t[ub.oScr + nfull * kLane], mask, 1, 1, 1, 8);
        s += ub.G(ub.oRed);
    }
    return s;
}

// --------------------------------------------------------------------------- C6 面板末尾部更新
// 记号：c2 = c+b，m = n-c，mr = n-c2；Vc = V[c:, c:c2]（m x b，行 stride n），Vcs = V[c2:, c:c2]。
// 代数（f64 已证）：Rg = R - Vc P - Y Q + Vc Tp^T (G Q)，R = Mprev[c:, c2:]，P = Tp^T L，
// L = Vc^T R，Y = Mprev Vc，G = Vc^T Y，Q = Tp Vcs^T。
// 取 TpN = -Tp 把**全部符号翻成正号**（C6 只需要 1 个累加缓冲 + acc）：
//   P' = TpN^T L = -P ;  Q' = TpN Vcs^T = -Q ;  GQ' = G Q' = -GQ ;  Pq' = TpN^T GQ' = +Tp^T(GQ)
//   ⇒ Rg = R + Vc P' + Y Q' + Vc Pq'
// A/V 全是**子矩阵视图**（ldA/ldB = n），一次拷贝都不做 —— A7 = 0 的来源。
template <typename MMT>
__aicore__ inline void SytrdPanelEnd(EighGemm<MMT>& gemm, SytrdBuffers& bf, SytrdUb& ub,
                                     const Small& sm, int64_t n, int64_t c, int64_t b,
                                     int64_t m, int64_t mr) {
    const int64_t c2 = c + b;
    __gm__ float* As = bf.A.base;
    __gm__ float* Vs = bf.V.base;
    __gm__ float* Ss = bf.small.base;
    __gm__ float* TpNS = bf.TpN.base + (c / kBS) * kBS * kBS;   // 本面板的 -Tp 槽（p ≥ 1 时不能用槽 0）
    __gm__ float* L   = Ss + sm.oL;
    __gm__ float* P   = Ss + sm.oP;
    __gm__ float* GQ  = Ss + sm.oGQ;
    __gm__ float* Pq  = Ss + sm.oPq;
    __gm__ float* Y   = Ss + sm.oY;
    __gm__ float* G   = Ss + sm.oG;
    __gm__ float* Acc = Ss + sm.oAcc;
    __gm__ float* Vc  = Vs + c * n + c;      // m x b，行 stride n
    __gm__ float* Vcs = Vs + c2 * n + c;     // mr x b，行 stride n

    gemm.Mul(Vc, true, As + c * n + c2, n, false, L, b, mr, m, false, n);       // L
    gemm.Mul(TpNS, true, L, mr, false, P, b, mr, b, false, kBS);                // P' = TpN^T L
    gemm.Mul(bf.Mcols.base, true, Vc, n, false, Y, m, b, m, false, m);           // Y
    gemm.Mul(Vc, true, Y, b, false, G, b, b, m, false, n);                      // G
    gemm.Mul(TpNS, false, Vcs, n, true, L, b, mr, b, false, kBS);               // Q'（复用 L 缓冲）
    gemm.Mul(G, false, L, mr, false, GQ, b, mr, b);                             // GQ = G Q'
    gemm.Mul(TpNS, true, GQ, mr, false, Pq, b, mr, b, false, kBS);              // Pq'
    gemm.Mul(Vc, false, P, mr, false, Acc, m, mr, b, false, n);                 // Acc = Vc P'
    gemm.Mul(Y, false, L, mr, false, Acc, m, mr, b, true);                             // + Y Q'
    gemm.Mul(Vc, false, Pq, mr, false, Acc, m, mr, b, true, n);                 // + Vc Pq'

    // A[c:, c2:] = R + Acc（行块 DMA + 向量加；R 直接读 A）
    //   ✓ 多块 DMA 的 UB 行 stride 只能按 32B 计 ⇒ 仅当 mr%8==0 用行块；
    //   ✗ 否则（只可能是最后一个面板 mr=2）逐行单块，量级 O(8) 次。
    const int64_t ldU = Ruf8(mr);
    const bool blkOk = ((mr % 8) == 0);
    for (int64_t i0 = 0; i0 < m; i0 += kChunk) {
        const int64_t rows = (m - i0 < kChunk) ? (m - i0) : kChunk;
        if (blkOk) {
            DmaIn(ub, ub.oChunk, ldU, As + (c + i0) * n + c2, rows, mr, n);
            DmaIn(ub, ub.oChunk2, ldU, Acc + i0 * mr, rows, mr, mr);
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                DmaIn(ub, ub.oChunk + r * ldU, ldU, As + (c + i0 + r) * n + c2, 1, mr, n);
                DmaIn(ub, ub.oChunk2 + r * ldU, ldU, Acc + (i0 + r) * mr, 1, mr, mr);
            }
        }
        AscendC::Add(ub.t[ub.oChunk], ub.t[ub.oChunk], ub.t[ub.oChunk2], (uint32_t)(rows * ldU));
        if (blkOk) {
            DmaOut(As + (c + i0) * n + c2, ub, ub.oChunk, ldU, rows, mr, n);
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                DmaOut(As + (c + i0 + r) * n + c2, ub, ub.oChunk + r * ldU, ldU, 1, mr, n);
            }
        }
    }
    // A[c2:, c:c2] = (A[c:, c2:])^T —— 一次 cube 转置（借 I），C 紧凑 mr x b
    gemm.Mul(As + c * n + c2, true, bf.I.base, n, false, Acc, mr, b, m, false, n);
    if ((b % 8) == 0) {
        DmaIn(ub, ub.oChunk, Ruf8(b), Acc, mr, b, b);
        DmaOut(As + c2 * n + c, ub, ub.oChunk, Ruf8(b), mr, b, n);
    } else {                                  // 最后一个面板（b=6 ⇒ 24B 块），逐行
        for (int64_t r = 0; r < mr; ++r) {
            DmaIn(ub, ub.oChunk + r * Ruf8(b), Ruf8(b), Acc + r * b, 1, b, b);
            DmaOut(As + (c2 + r) * n + c, ub, ub.oChunk + r * Ruf8(b), Ruf8(b), 1, b, n);
        }
    }
}

// --------------------------------------------------------------------------- 全流程
// A（n x n 全存对称）-> (d, e, V, tau)。doC8=false 只给 P1 对拍用。
// 逐列小向量全部住 UB；GM 只出现在 DMA 和收尾几处 O(1) 读取。
template <typename MMT>
__aicore__ inline void SytrdBlocked(EighGemm<MMT>& gemm, SytrdBuffers& bf,
                                    int64_t n, int64_t bs = kBS, bool doC8 = true) {
    Small sm;
    SytrdUb ub;                       // 本函数的 UB 舞台（旧址：外部传参 ⇒ 现在改成内部自建）
    ub.Init(gemm.ubPipe, n);
    EIGH_CHECK(bs == kBS && "Tp 槽按 kBS 分面板，面板宽度必须等于 kBS");
    EIGH_CHECK(n % 8 == 0 && "本实现要求 n 是 8 的倍数（DMA 块长 32B 对齐）");
    // [w522] 一次 Duplicate 清整块 UB（原来 ub.total 次标量写：n=200 是 16 440 次！）
    AscendC::Duplicate(ub.t[0], 0.0f, (uint32_t)ub.total);      // 尾部 pad 必须恒 0
    BuildIdentity(ub, bf.I, n);

    for (int64_t c = 0; c + 3 <= n; c += bs) {
        const int64_t b = ((n - 2) - c < bs) ? ((n - 2) - c) : bs;
        const int64_t c2 = c + b;
        const int64_t m = n - c;
        const int64_t mr = n - c2;
        sm.Init(b, m, mr);
        EIGH_CHECK(sm.total <= SmallFloats(n));

        __gm__ float* Vps = bf.Vp.base;
        __gm__ float* AVs = bf.AV.base;

        // 面板起点快照：Mcols = A[c:,c:]^T（列主序 m x m），一次 cube 转置
        gemm.Mul(bf.A.base + c * n + c, true, bf.I.base, n, false, bf.Mcols.base,
                 m, m, m, false, n);

        const int64_t oT = ub.oT;

        for (int64_t j = 0; j < b; ++j) {
            const int64_t k = c + j;
            DmaLinIn(ub, ub.oCol, bf.Mcols.base + j * m, m);       // col = Mprev[:, j]
            if (j > 0) {
                // g[q] = V[k, c+q] —— V 的当前面板块要到面板末尾才写（行主序跨行，逐列写是 A7 老病），
                // 所以这里读 UB 影子 oVm（列 j 的 j 个分量连续）。
                // u = T[0:j,0:j] g
                // [w522] 标量 j^2 → 向量 j 次（T 的**行**是连续的，g 在 oVm 里按列连续）
                EIGH_PROF_AT(4);
                // [w522] u[q] = T 行 q · g 立即消费（不再绕 oGuw 存/取：省 2j 次标量）
                DmaLinIn(ub, ub.oBlk, AVs, j * m);
                for (int64_t q = 0; q < j; ++q) {
                    const float uq = UbDot(ub, oT + q * kBS, ub.oVm + j * kBS, j);
                    AscendC::Axpy(ub.t[ub.oCol], ub.t[ub.oBlk + q * m], -uq, (uint32_t)m);
                }
                // w = Vp^T col ; g2 = T^T w ; col -= Vp g2
                DmaLinIn(ub, ub.oBlk, Vps, j * m);
                // [w522] w[q] = v_qᵀ col，算出来直接喂给下面的 Axpy 扫描（不落 UB）
                // [w522] g2 = T^T w —— 标量 j^2 → 向量 j 次。
                //   T **上三角**⇒ T[q][p] 只在 p >= q 处非零（A3 断言的就是这条），
                //   而 g2[p] = Σ_q T[q][p] w[q] ⇒ 第 q 行只往 g2[q .. j-1] 加，
                //   即一次 Axpy(g2+q, T 行 q + q, w[q], j-q)。不需要 T 的转置副本。
                //   2026-10-31 踩坑记录：第一版写成 "往 g2[0..q] 加"，等价于只留了对角元
                //   （p<=q 且 p>=q ⇒ p==q），res 1e-6 → 2.0。判定靠"只退回这一处"的二分。
                EIGH_PROF_AT(5);
                AscendC::Duplicate(ub.t[ub.oGuw + 2 * kBS], 0.0f, (uint32_t)kBS);
                for (int64_t q = 0; q < j; ++q) {
                    const float wq = UbDot(ub, ub.oCol, ub.oBlk + q * m, m);
                    AscendC::Axpy(ub.t[ub.oGuw + 2 * kBS + q], ub.t[oT + q * kBS + q],
                                  wq, (uint32_t)(j - q));
                }
                for (int64_t q = 0; q < j; ++q) {
                    AscendC::Axpy(ub.t[ub.oCol], ub.t[ub.oBlk + q * m],
                                  -ub.G(ub.oGuw + 2 * kBS + q), (uint32_t)m);
                }
            }

            // alpha = col[j]，y = col[j+1:]
            const float alpha = ub.G(ub.oCol + j);
            const bool hasTail = (m - j - 1) > 0;
            const float y0 = hasTail ? ub.G(ub.oCol + j + 1) : 0.0f;
            LarfgOut lo;
            lo.beta = y0;
            lo.tau = 0.0f;
            if (hasTail) {
                lo = LarfgUb(y0, ub, ub.oCol + j + 1, m - j - 2);
            } else {
                ub.S(ub.oCol + j + 1, 1.0f);
            }

            // C7：本列定稿（只写 d/e/tau 的 UB 累加器，**不写 A**）
            ub.S(ub.oDe + k, alpha);
            ub.S(ub.oDe + n + k, lo.beta);
            ub.S(ub.oDe + 2 * n + k, lo.tau);

            // v_full；V[k+1:, k] = v；Vp[:, j] = v_full
            // [w522] 向量化：头部清零 1 次 Duplicate，尾部拷贝 1 次 Adds(+0)
            EIGH_PROF_AT(2);
            AscendC::Duplicate(ub.t[ub.oVfull], 0.0f, (uint32_t)(j + 1));
            if (m - j - 1 > 0) {
                AscendC::Adds(ub.t[ub.oVfull + j + 1], ub.t[ub.oCol + j + 1], 0.0f,
                              (uint32_t)(m - j - 1));
            }
            // V 的写入**推迟到面板末尾**用一次 cube 转置完成：V 是行主序，逐列写是跨行访问，
            // 4B 块在真机上无法打包（DataCopyPad 的多块要求 32B 行宽）⇒ 逐列只能标量写，
            // 那是 A7 的旧病。这里只把 v_full 落到 Vp（列主序，连续），最后一次性转置进 V。
            DmaLinOut(Vps + j * m, ub, ub.oVfull, m);
            EIGH_PROF_AT(3);
            // [w522] oVm[ii*kBS + j] = vfull_j[ii]，但只有 ii > j 的项**会**被后面的列读到
            //   （列 j 读的是 oVm[j*kBS + q] = vfull_q[j]，q<j ⇒ 写作时 ii=j、写入列 jj=q ⇒ ii>jj），
            //   而 vfull_j[ii] 在 ii <= j 处本来就是 0 ⇒ 只写 ii > j，标量减半（32 → 平均 15/列）。
            for (int64_t ii = j + 1; ii < b; ++ii) {       // oVm[ii*kBS+q] = vfull_q[ii]
                ub.S(ub.oVm + ii * kBS + j, ub.G(ub.oVfull + ii));
            }

#if EIGH_BIG_ASSERT
            EIGH_CHECK(ub.G(ub.oVfull + j + 1) == 1.0f);        // A1（C2）
            for (int64_t p = j + 1; p < kBS; ++p) {             // A3（C1）
                EIGH_CHECK(ub.G(oT + p * kBS + j) == 0.0f);
            }
#endif

            if (j > 0) {
                // g2 = Vp^T v_full ; T[p][j] = -tau (T[0:j,0:j] g2)
                for (int64_t q = 0; q < j; ++q) {
                    ub.S(ub.oGuw + 2 * kBS + q, UbDot(ub, ub.oVfull, ub.oBlk + q * m, m));
                }
                // [w522] 同上：T 的行 × g2（连续）—— dlarft 的 T[:,j] 递推
                EIGH_PROF_AT(6);
                for (int64_t p = 0; p < j; ++p)
                    ub.S(oT + p * kBS + j, -lo.tau * UbDot(ub, oT + p * kBS, ub.oGuw + 2 * kBS, j));
            }
            ub.S(oT + j * kBS + j, lo.tau);

            // AV[:, j] = Mprev v_full（一次 matvec = 一次 GEMM）
            gemm.Mul(bf.Mcols.base, true, Vps + j * m, 1, false, AVs + j * m, m, 1, m, false, m);
        }

        // 本面板 T 落 GM：Tp（+tau，回代吃）与 TpN（-Tp，C6 吃），各 1 次 DMA
        {
            const int64_t p = c / bs;
            DmaOut(bf.ws + bf.offTp + p * kBS * kBS, ub, oT, kBS, b, kBS, kBS);
            EIGH_PROF_AT(9);
        AscendC::Muls(ub.t[oT], ub.t[oT], -1.0f, (uint32_t)(kBS * kBS));   // TpN = -Tp
            DmaOut(bf.ws + bf.offTpN + p * kBS * kBS, ub, oT, kBS, b, kBS, kBS);
        }

        // V[c:, c:c2] = Vp^T —— 面板反射子落盘（一次 cube 转置 + 两次 DMA，标量 0 次）
        //
        // Mul 的 C **恒紧凑**（行 stride = n_arg），而 V 的行 stride 必须是 n，所以不能让
        //   cube 直接写 V 的子块。2026-10-31 踩了两个坑，都记在这里：
        //     n_arg = n     ⇒ C 每行多写 c 列，踩掉 V 下一行的开头 ⇒ res 1e-6 → 0.73
        //     n_arg = n - c ⇒ C 行距变成 n-c，V 整体错位    ⇒ res → 0.97
        //   正确做法：cube 写紧凑 Vpan（m x pr，pr = Ruf8(b)，列 ≥ b 由 B = I 保证是 0），
        //   再按 V 的行 stride n 分 b 行 DMA 落盘。中转借 oT（此时 Tp/TpN 已落 GM）。
        {
            const int64_t pr = Ruf8(b);
            gemm.Mul(Vps, true, bf.I.base, n, false, bf.Vpan.base, m, pr, b, false, m);
            // m 可到 n（面板 0），所以按 32 行一块中转：每块 rr x pr ≤ 32 x 32 = 1024 = oT 大小。
            for (int64_t r0 = 0; r0 < m; r0 += kChunk) {
                const int64_t rr = (m - r0 < kChunk) ? (m - r0) : kChunk;
                DmaIn(ub, oT, pr, bf.Vpan.base + r0 * pr, rr, pr, pr);
                if (b % 8 == 0) {
                    DmaOut(bf.V.base + (c + r0) * n + c, ub, oT, pr, rr, b, n);
                } else {
                    for (int64_t q = 0; q < rr; ++q) {   // 行数非 32B 倍数时只能逐行（pad）
                        DmaOut(bf.V.base + (c + r0 + q) * n + c, ub, oT + q * pr, pr, 1, b, b);
                    }
                }
            }
            AscendC::Duplicate(ub.t[oT], 0.0f, (uint32_t)(kBS * kBS));   // 下一面板的 T 起点
        }

        if (c2 < n) {
            SytrdPanelEnd(gemm, bf, ub, sm, n, c, b, m, mr);
        }
    }

    // 最后两列（A 的这三个位置由最后一个面板的 C6 写好）
    ub.S(ub.oDe + (n - 2), bf.A.Get((n - 2) * n + (n - 2)));
    ub.S(ub.oDe + (n - 1), bf.A.Get((n - 1) * n + (n - 1)));
    ub.S(ub.oDe + n + (n - 2), bf.A.Get((n - 1) * n + (n - 2)));

    if (doC8) MakeNonNegativeUb(ub, n);
    DmaLinOut(bf.d.base, ub, ub.oDe, n);
    DmaLinOut(bf.e.base, ub, ub.oDe + n, n);
    DmaLinOut(bf.tau.base, ub, ub.oDe + 2 * n, n);
#if EIGH_BIG_ASSERT
    if (doC8) {
        for (int64_t k = 0; k < n - 1; ++k) EIGH_CHECK(ub.G(ub.oDe + n + k) >= 0.0f);   // A4（C8）
    }
#endif
}

}  // namespace eighb
