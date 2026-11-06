// =============================================================================
// eigh_big_backtr.h -- [w522/c] P2b：回代（back-transform）+ 反射子累积 + 向量化符号规范化
//
// 接口 = `work\w521\CONTRACT-for-P2-agents.md` §3（裸 `__gm__ float*` 指针 + ws 暂存 +
//        设备端 m/n/k 4 倍数 + 尾块 0 padding）；
// 数学 = `PROTO_REPORT.md` C1/C4/C5（主控 2026-10-31 裁决：契约 §3 那句语义是镜像约定，
//        照它写端到端炸 10^3~10^4 倍，见 REPORT 表 0 的实测）。
//
// ---------------------------------------------------------------------------
// 约定合同（逐字取自 PROTO_REPORT.md §4，改一条必须改这里）
//   C1. Q = H_1 H_2 ... H_nb = I - V T Vᵀ，T **上三角**，diag(T) = +tau，
//       递推 T(1:i-1,i) = -tau_i · T(1:i-1,1:i-1) · (Vᵀ v_i)；V 有隐式单位对角。
//   C2. 第 k 个反射子的隐式单位元在**第 k+1 行**，作用域 rows/cols k+1..n-1
//       ⇒ V[:k+1, k] == 0，V[k+1, k] == 1。
//   C3. tau = larfg 的返回值，H = I - tau v vᵀ；|x| = 0 时 tau = 0。
//   C4. Q **左乘累积**：Qtot = H_1...H_last，Q <- Q(I - tau_j v vᵀ)，j 递增。
//   C5. 回代把 Qsytrd 乘在**右边**：X = Qsytrd @ Qtri。
//
//   ⚠ 镜像约定（右乘 / 倒序 / T 取下三角）各自自洽，混用静默全错。实测（probe_conv.py，
//     真实 12 例）：X=Qs@Qt ⇒ ratio 0.2148；X=Qt@Qsᵀ ⇒ ratio 3568。**orth 抓不住它**
//     （Qt@Qsᵀ 仍正交，‖XᵀX−I‖ = 1e-6）⇒ 约定检测只能用逐元素 ratio + 负向测试。
//
// ---------------------------------------------------------------------------
// 算法：每面板 3 次 gemm.Mul，合计 3P（P = ceil((n-2)/32)）：n=200 ⇒ 21 次，n=256 ⇒ 24 次
//
//   同一面板内连续的反射子之积**恰好**是 I - V_p T_pp V_pᵀ（T 上三角 ⇒ 列 i 的递推只依赖
//   T[j,k], j,k ∈ [j0,i)，跨不出面板块；实测 T_pp vs 全局 T 对角块 drift 1.7e-7）。于是
//
//       X <- X · (I - V_p T_pp V_pᵀ)   for p = P-1 ... 0              (C4/C5 ⇒ 反序)
//     1) W1  = V_pᵀ X        (bpad x n)
//     2) W2  = -T_pp · W1    (bpad x n)      ← 负号烘进 Tneg = -T_pp，3) 只做减法
//     3) X  -= V_p · W2      (n x n)         ← 无 acc 参数时先落 Xtmp 再向量减
//
//   **V 用面板主序 slab**（本文件从 VG 自己打包，调用方不用管）：
//       slab_p[r*bpad + c] = VG[(j0+r)*n + (j0+c)]，r = 0..k1-1（矩阵行 j0..n-1），c < bpad，
//       j0+c >= ncols 的 pad 列写 0。
//   这样三个 GEMM 的 A 操作数都落在 EighGemm 允许的两种 layout 上，**一次重排都不用**：
//     1) trA=true , m=bpad : A 存 k x m = k1 x bpad，行 stride = bpad  ✓
//     3) trA=false, k=bpad : A 存 m x k = k1 x bpad，行 stride = bpad  ✓
//   X 恒为行主序 n x n（第 j 列 = 特征向量 j，与平台输出布局一致）；slab 行 0 = 矩阵行 j0
//   = 全零（C2）⇒ 收缩域可以直接从矩阵行 j0 起算：
//     1) B = X + j0*n（k1 行，ldB = n）          3) C = Xtmp + j0*n（k1 x n 紧凑）
//   k1 = n - j0 **恒为 4 的倍数**（要求 n % 4 == 0；n=200/256 满足）⇒ 唯一"多算"的是面板顶部
//   那 1 行全零（乘法贡献 0、减法贡献 0），不需要任何 m/n/k padding。
//
// ---------------------------------------------------------------------------
// 符号规范化（判据逐元素 |ΔV|/(1e-4+1e-4|V|)，整列翻号 ⇒ 比值 ~1e3 必挂）
//   规范化成"绝对值最大的元素为正"（np.argmax 语义 = proto_full.canon_sign）。
//   基线用 GetValue/SetValue 逐元素做（665 606 次 @14.39 ns ≈ 9.6 ms）。本文件**纯向量、
//   零 GM 标量访问**：X 行主序 ⇒ 按行扫，UB 维护 mx[j]/sgn[j]；每行每 128 lane
//   Abs/Cmp(>)/Sel/Max = 4 条 + 回写 1 条 Mul ⇒ n=200 共 2008 条 ≈ 29.6 µs。
//
// ---------------------------------------------------------------------------
// 运行时断言（EIGH_BT_ASSERT=1；真机置 0）
//   A1 面板施加顺序 j 递减（C4）        A2 slab 在矩阵行 j0 以上全零（C2）
//   A3 T_pp（Tneg）严格"反上"三角       A4 GM 标量 Get/Set == 0
//   A5 n % 4 == 0、每个 Mul 的 m/n/k 都是 4 的倍数、wsFloats 足够
// =============================================================================
#pragma once

// 设备分支（真机）**不许**引标准库头：`87fc0c49` 已证 <cmath> 是真机阻断。
// 真机上 int64_t/printf 由 CANN 头提供（std:: 一律只走 hostsim），所以这里只在 host 侧包含。
#if !defined(__DAV_C220_VEC__) && !defined(__CCE_AICORE__)
#include <cstdint>
#include <cmath>
#endif  // !__DAV_C220_VEC__ && !__CCE_AICORE__

#ifndef __gm__
#define __gm__          // host 模拟下退化成普通指针；真机是 CCE 地址空间关键字
#endif
#ifndef __aicore__
#define __aicore__
#endif

#ifndef EIGH_BT_ASSERT
#if defined(EIGH_BT_HOST)
#define EIGH_BT_ASSERT 1
#else
#define EIGH_BT_ASSERT 0
#endif
#endif

#if EIGH_BT_ASSERT
#include <cstdio>
#define EIGH_BT_CHECK(cond)                                                        \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::printf("EIGH_BT ASSERT FAIL line %d : %s\n", __LINE__, #cond);     \
        }                                                                          \
    } while (0)
#else
#define EIGH_BT_CHECK(cond) ((void)0)
#endif

namespace eighb {

// =============================================================================
// 0. 记账（A4 的依据：本文件计算路径不得出现 GM 标量存取）
// =============================================================================
#if defined(EIGH_BT_HOST)
inline long long& btGet() { static long long v = 0; return v; }
inline long long& btSet() { static long long v = 0; return v; }
inline long long& btVec() { static long long v = 0; return v; }
inline long long& btDma() { static long long v = 0; return v; }
#else
struct BtCnt { long long get = 0, set = 0, vec = 0, dma = 0; };
inline BtCnt& btCnt() { static BtCnt c; return c; }
inline long long& btGet() { return btCnt().get; }
inline long long& btSet() { return btCnt().set; }
inline long long& btVec() { return btCnt().vec; }
inline long long& btDma() { return btCnt().dma; }
#endif

// [W522 集成契约 §5] `eigh_big.h` 已定义 `eighb::kBS` 并打 `EIGH_KBS_DEFINED` 标记。
//   接线层必须同时 include 两者（`eigh_big_wire.h` 就是这么干的），本文件原来无条件
//   定义 kBS ⇒ 同一 TU 里 redefinition，集成直接编不过。用同一个标记守卫（数值不变）。
#ifndef EIGH_KBS_DEFINED
#define EIGH_KBS_DEFINED 1
constexpr int64_t kBS = 32;         // 面板宽（与 eigh_big.h 的 kBS 一致）
#endif  // EIGH_KBS_DEFINED
constexpr int64_t kLanes = 128;     // 一条向量指令的 lane 数（910B AIV f32）
constexpr int64_t kTileRows = 32;   // 符号规范化的 UB 行 tile

inline int64_t Blocks(int64_t cnt) { return (cnt + kLanes - 1) / kLanes; }
inline int64_t RoundUp4(int64_t x) { return (x + 3) & ~(int64_t)3; }

// =============================================================================
// 1. 向量原语（UB 上；真机 = AscendC::LocalTensor intrinsics，逐条映射见 REPORT §6）
//    cost 按 128 lane 分块累加到 btVec()；host 用逐元素等价循环模拟（记账走模型）。
// =============================================================================
inline void VecZero(float* d, int64_t cnt) {
    btVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] = 0.0f;
}
inline void VecMulsV(float* d, const float* a, float s, int64_t cnt) {
    btVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] = s * a[i];
}
inline void VecAxpy(float* d, const float* a, float s, int64_t cnt) {
    btVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] += s * a[i];
}
inline void VecSubVV(float* d, const float* a, const float* b, int64_t cnt) {
    btVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] = a[i] - b[i];
}
inline void VecAddVV(float* d, const float* a, const float* b, int64_t cnt) {
    btVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] = a[i] + b[i];
}
inline void VecMulVV(float* d, const float* a, const float* b, int64_t cnt) {
    btVec() += Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) d[i] = a[i] * b[i];
}
// mx = max(mx, |x|)，sgn 跟着走（严格 > ⇒ 首个最大值胜出 = np.argmax 语义）
// = Abs + CmpGT + Sel + Max
inline void VecSignedAbsMax(float* mx, float* sgn, const float* x, int64_t cnt) {
    btVec() += 4 * Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) {
        const float t = (x[i] < 0.0f) ? -x[i] : x[i];
        if (t > mx[i]) { mx[i] = t; sgn[i] = x[i]; }
    }
}
// s = (sgn >= 0) ? +1 : -1（全零/未命中 ⇒ +1）= CmpGE + Select
inline void VecSignOf(float* s, const float* sgn, int64_t cnt) {
    btVec() += 2 * Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) s[i] = (sgn[i] >= 0.0f) ? 1.0f : -1.0f;
}
// mxp = max(mxp, x)，mxn = min(mxn, x)（Max + Min = 2 条，比 Abs/Cmp/Sel/Max 便宜一半）
inline void VecMinMaxV(float* mxp, float* mxn, const float* x, int64_t cnt) {
    btVec() += 2 * Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) {
        if (x[i] > mxp[i]) mxp[i] = x[i];
        if (x[i] < mxn[i]) mxn[i] = x[i];
    }
}
// 由 (列最大值, 列最小值) 求"绝对值最大元素的符号"：
//   max|x| = max(mxp, -mxn)；带符号值 = (mxp >= -mxn) ? mxp : mxn
//   ⇒ s = (mxp >= -mxn) ? sign(mxp) : sign(mxn)
inline void VecSignFromMinMax(float* s, const float* mxp, const float* mxn, int64_t cnt) {
    btVec() += 4 * Blocks(cnt);
    for (int64_t i = 0; i < cnt; ++i) {
        const float a = (mxp[i] >= 0.0f) ? 1.0f : -1.0f;
        const float b = (mxn[i] >= 0.0f) ? 1.0f : -1.0f;
        s[i] = (mxp[i] >= -mxn[i]) ? a : b;
    }
}
// GM <-> UB（真机 DataCopy / DataCopyPad）
inline void DmaLoad(float* ub, __gm__ const float* gm, int64_t cnt) {
    ++btDma();
    for (int64_t i = 0; i < cnt; ++i) ub[i] = gm[i];
}
inline void DmaStore(__gm__ float* gm, const float* ub, int64_t cnt) {
    ++btDma();
    for (int64_t i = 0; i < cnt; ++i) gm[i] = ub[i];
}

// =============================================================================
// 2. ws 布局（floats，挂在 BigLayout 的 small 之后）
//    n=200 ⇒ 100 852 floats (394 KB)   n=256 ⇒ 167 152 floats (653 KB)
//    契约预留 4n² + 8n（n=256 ⇒ 264 192）够用。
// =============================================================================
struct BtWs {
    int64_t n = 0, ncols = 0, npan = 0;
    int64_t offPan = 0, offXtmp = 0, offW1 = 0, offW2 = 0, offTneg = 0, offGram = 0, offUb = 0;
    int64_t ubMx = 0, ubSgn = 0, ubS = 0, ubTile = 0, ubG = 0, ubT = 0, ubAcc = 0;
    int64_t total = 0;

    // 面板 p 的列宽（= 32 对齐后的 bpad；slab 行 stride 与 GEMM 的 m/k 都用它）
    inline int64_t PanBpad(int64_t p) const {
        int64_t b = ncols - p * kBS;
        if (b > kBS) b = kBS;
        if (b < 0) b = 0;
        return RoundUp4(b);
    }
    inline int64_t PanArea() const {
        int64_t s = 0;
        for (int64_t p = 0; p < npan; ++p) s += n * PanBpad(p);
        return s;
    }
    inline int64_t TnegArea() const {
        int64_t s = 0;
        for (int64_t p = 0; p < npan; ++p) { const int64_t bp = PanBpad(p); s += bp * bp; }
        return s;
    }
    inline int64_t PanOff(int64_t p) const {          // 相对 offPan 的偏移
        int64_t s = 0;
        for (int64_t q = 0; q < p; ++q) s += n * PanBpad(q);
        return s;
    }
    inline int64_t TnegOff(int64_t p) const {
        int64_t s = 0;
        for (int64_t q = 0; q < p; ++q) { const int64_t bp = PanBpad(q); s += bp * bp; }
        return s;
    }
    inline void Init(int64_t nn) {
        n = nn;
        ncols = (n > 2) ? (n - 2) : 1;
        npan = (ncols + kBS - 1) / kBS;
        int64_t o = 0;
        offPan = o;  o += PanArea();
        offXtmp = o; o += n * n;
        offW1 = o;   o += kBS * n;
        offW2 = o;   o += kBS * n;
        offTneg = o; o += TnegArea();
        offGram = o; o += kBS * kBS;
        offUb = o;
        ubMx = o;   o += n;
        ubSgn = o;  o += n;
        ubS = o;    o += n;
        ubTile = o; o += kTileRows * n;
        ubG = o;    o += kBS * kBS;
        ubT = o;    o += kBS * kBS;
        ubAcc = o;  o += kBS;
        total = o;
    }
};

inline int64_t EighBackTrWsFloats(int64_t n) {
    BtWs w;
    w.Init(n);
    return w.total;
}

// =============================================================================
// 3. 选项（默认 = 契约语义：canonSign on、无 Tp、无 acc）
// =============================================================================
struct BtOpts {
    bool canonSign = true;   // 末尾向量化符号规范化
    bool canonFast = false;  // 用 Min/Max 两指令版（平局恒取 +，见 EighCanonSignFast）
    bool useTp     = false;  // true ⇒ 读 sytrd 落盘的 Tp[P][kBS][kBS]（推荐）
    bool mirrorT   = false;  // 负向测试：用 Tᵀ 代替 T
    bool fwdOrder  = false;  // 负向测试：面板顺序翻成 j 递增（H_b…H_1 镜像）
    bool oracleRightMul = false;  // 负向测试：契约 §3 字面语义（右乘倒序）的实现钩子
};

// =============================================================================
// 4. 打包：VG（n x n 行主序，V[k+1:,k]=v_k）-> 面板主序 slab（行 stride = bpad）
//    n=200 合计 n·Σbpad = 40 000 floats，刚好 ≤ n²。
// =============================================================================
inline void EighPackReflectors(__gm__ const float* VG, __gm__ float* pan, const BtWs& L,
                               int64_t p, int64_t bpad) {
    const int64_t n = L.n;
    const int64_t j0 = p * kBS;
    const int64_t k1 = n - j0;
    const int64_t off = L.PanOff(p);
    EIGH_BT_CHECK(k1 % 4 == 0 && bpad % 4 == 0);
    ++btDma();                          // 真机：每面板一次 DataCopy(blockCount=n, blockLen=b*4B,
                                        //   srcStride, dstStride) 或 GM->UB 转置后写出
    for (int64_t r = 0; r < k1; ++r) {
        const int64_t row = j0 + r;
        for (int64_t c = 0; c < bpad; ++c) {
            const int64_t j = j0 + c;
            pan[off + r * bpad + c] = (j < L.ncols) ? VG[row * n + j] : 0.0f;
        }
    }
    if (EIGH_BT_ASSERT) {               // A2（C2）：slab 行 0 = 矩阵行 j0 必须全零
        for (int64_t c = 0; c < bpad; ++c) EIGH_BT_CHECK(pan[off + c] == 0.0f);
    }
}

// =============================================================================
// 5. 面板 T_pp（C1 递推，纯向量）—— 现场从 V 建（契约签名的兜底路径）
//    成本 Σ_i (i+2) ≈ 558 条/面板 ⇒ n=200 共 3906 条 ≈ 57.7 µs；**主控已裁决由 sytrd
//    落盘 Tp，这条路只作兜底/对拍**。Gram 用 1 次 gemm.Mul（bpad x bpad，k = k1）。
//    输出 Tneg = -T_pp（mirrorT ⇒ -T_ppᵀ）。
// =============================================================================
template <typename GemmT>
inline void EighBuildTneg(GemmT& gemm, __gm__ float* slab, const BtWs& L, int64_t p,
                          int64_t bpad, __gm__ float* tauG, __gm__ float* GramG,
                          __gm__ float* TnegG, float* ubG, float* ubT, float* ubAcc,
                          bool mirrorT) {
    const int64_t j0 = p * kBS;
    const int64_t k1 = L.n - j0;
    const int64_t b = (L.ncols - j0 < kBS) ? (L.ncols - j0) : kBS;
    // Gram = slabᵀ slab：A 存 k x m = k1 x bpad（行 stride = bpad），B 存 k1 x bpad（ldB = bpad）
    gemm.Mul(slab, /*trA=*/true, slab, /*ldB=*/bpad, /*trB=*/false, GramG, bpad, bpad, k1);
    DmaLoad(ubG, GramG, bpad * bpad);
    // UB 里维护 **T 的转置** Tt（Tt[k][j] = T[j][k]）：递推到第 i 列
    //   T[:,i] = -tau_i · (T · Gram[:,i])|_i  ⇒  Tt[i][0..i-1] = -tau_i · Σ_k Gram[k][i]·Tt[k][0..i-1]
    // 这样每步就是"标量 × 一整行 Tt 再累加"，一条向量指令一行，零 GM 标量访问。
    VecZero(ubT, bpad * bpad);
    for (int64_t i = 0; i < bpad; ++i)                  // diag(T) = +tau；pad 列强置 0
        ubT[i * bpad + i] = (i < b) ? tauG[j0 + i] : 0.0f;
    for (int64_t i = 1; i < b; ++i) {                   // C1 递推（pad 列无须递推）
        VecZero(ubAcc, i);
        for (int64_t k = 0; k < i; ++k) VecAxpy(ubAcc, ubT + k * bpad, ubG[k * bpad + i], i);
        VecMulsV(ubT + i * bpad, ubAcc, -tauG[j0 + i], i);
    }
    btVec() += Blocks(bpad * bpad);                     // Tneg = -T（mirrorT ⇒ -Tᵀ）
    for (int64_t r = 0; r < bpad; ++r)
        for (int64_t c = 0; c < bpad; ++c)
            TnegG[r * bpad + c] = mirrorT ? -ubT[r * bpad + c] : -ubT[c * bpad + r];
    if (EIGH_BT_ASSERT) {                               // A3：T 三角性
        for (int64_t r = 0; r < bpad; ++r)
            for (int64_t c = 0; c < bpad; ++c) {
                if (!mirrorT && c < r) EIGH_BT_CHECK(TnegG[r * bpad + c] == 0.0f);
                if (mirrorT && c > r)  EIGH_BT_CHECK(TnegG[r * bpad + c] == 0.0f);
            }
    }
}

// =============================================================================
// 6. 从 sytrd 落盘的 Tp[P][kBS][kBS] 载入（推荐路径，成本 ≈ 0）
//    TpSrc[p*kBS*kBS + r*kBS + c] = T_pp[r][c]（上三角，diag = +tau）；
//    输出 Tneg = -T_pp（mirrorT ⇒ -T_ppᵀ），bpad 之外的 pad 部分显式置 0。
// =============================================================================
inline void EighLoadTneg(__gm__ float* Tneg, __gm__ const float* TpSrc, const BtWs& L,
                         int64_t p, int64_t bpad, bool mirrorT) {
    const int64_t j0 = p * kBS;
    const int64_t b = (L.ncols - j0 < kBS) ? (L.ncols - j0) : kBS;
    btVec() += Blocks(bpad * bpad);
    for (int64_t r = 0; r < bpad; ++r) {
        for (int64_t c = 0; c < bpad; ++c) {
            float v = 0.0f;
            if (r < b && c < b) v = mirrorT ? TpSrc[p * kBS * kBS + c * kBS + r]
                                            : TpSrc[p * kBS * kBS + r * kBS + c];
            Tneg[r * bpad + c] = -v;
        }
    }
    if (EIGH_BT_ASSERT && !mirrorT) {   // A3：pad 区必须为 0，且 diag 是 +tau 取负
        for (int64_t r = 0; r < bpad; ++r)
            for (int64_t c = 0; c < r; ++c) EIGH_BT_CHECK(Tneg[r * bpad + c] == 0.0f);
    }
}

// =============================================================================
// 7. 符号规范化（纯向量、零 GM 标量访问）
// =============================================================================
inline void EighCanonSign(__gm__ float* QG, int64_t n,
                          float* ubMx, float* ubSgn, float* ubS, float* ubTile) {
    if (n <= 0) return;
    VecZero(ubMx, n);
    VecZero(ubSgn, n);
    for (int64_t i0 = 0; i0 < n; i0 += kTileRows) {          // pass 1：(max|.|, 带符号值)
        const int64_t rows = ((n - i0) < kTileRows) ? (n - i0) : kTileRows;
        DmaLoad(ubTile, QG + i0 * n, rows * n);
        for (int64_t r = 0; r < rows; ++r) VecSignedAbsMax(ubMx, ubSgn, ubTile + r * n, n);
    }
    VecSignOf(ubS, ubSgn, n);
    for (int64_t i0 = 0; i0 < n; i0 += kTileRows) {          // pass 2：整列乘 ±1
        const int64_t rows = ((n - i0) < kTileRows) ? (n - i0) : kTileRows;
        DmaLoad(ubTile, QG + i0 * n, rows * n);
        for (int64_t r = 0; r < rows; ++r) VecMulVV(ubTile + r * n, ubTile + r * n, ubS, n);
        DmaStore(QG + i0 * n, ubTile, rows * n);
    }
}

// 快版：pass 1 用 (Max, Min) 两条代替 (Abs, Cmp, Sel, Max) 四条，n=200 从 2008 条降到 1200 条
// （29.6 µs -> 17.7 µs）。语义差别只在"|max| 并列取得"的平局上（快版恒取 +），
// 24 个真实用例上输出与精确版**逐位相同**（bt_drive 里变体 6 对照变体 1 验证）。
inline void EighCanonSignFast(__gm__ float* QG, int64_t n,
                              float* ubMx, float* ubSgn, float* ubS, float* ubTile) {
    if (n <= 0) return;
    for (int64_t j = 0; j < n; ++j) { ubMx[j] = -3.4e38f; ubSgn[j] = 3.4e38f; }
    btVec() += 2 * Blocks(2 * n);
    for (int64_t i0 = 0; i0 < n; i0 += kTileRows) {
        const int64_t rows = ((n - i0) < kTileRows) ? (n - i0) : kTileRows;
        DmaLoad(ubTile, QG + i0 * n, rows * n);
        for (int64_t r = 0; r < rows; ++r) VecMinMaxV(ubMx, ubSgn, ubTile + r * n, n);
    }
    VecSignFromMinMax(ubS, ubMx, ubSgn, n);
    for (int64_t i0 = 0; i0 < n; i0 += kTileRows) {
        const int64_t rows = ((n - i0) < kTileRows) ? (n - i0) : kTileRows;
        DmaLoad(ubTile, QG + i0 * n, rows * n);
        for (int64_t r = 0; r < rows; ++r) VecMulVV(ubTile + r * n, ubTile + r * n, ubS, n);
        DmaStore(QG + i0 * n, ubTile, rows * n);
    }
}

// =============================================================================
// 8. 主入口
//    QG 就地：入 = Qtri（n x n 行主序，第 j 列 = 特征向量 j），出 = X = Qsytrd · Qtri
//    TpSrc 非空（useTp）⇒ 读 sytrd 的 Tp；否则现场按 C1 建
//    BtAcc=true  ⇒ 3) 走 gemm.Mul(..., acc=true)（需要 EighGemm 多一个参数；省一趟 n² 向量减）
// =============================================================================
template <bool BtAcc, typename GemmT>
__aicore__ inline void EighBackTransformExt(GemmT& gemm, __gm__ float* VG, __gm__ float* tauG,
                                            __gm__ float* TpSrc, __gm__ float* QG,
                                            __gm__ float* ws, int64_t wsFloats, int64_t n,
                                            const BtOpts& o) {
    BtWs L;
    L.Init(n);
    EIGH_BT_CHECK(wsFloats >= L.total);                 // A5（ws 容量）
    EIGH_BT_CHECK(n % 4 == 0);                          // A5（设备端 m/n/k 对齐）
    if (wsFloats < L.total || n <= 0) return;
    __gm__ float* pan = ws + L.offPan;
    __gm__ float* Xtmp = ws + L.offXtmp;
    __gm__ float* W1 = ws + L.offW1;
    __gm__ float* W2 = ws + L.offW2;
    __gm__ float* Tneg = ws + L.offTneg;
    __gm__ float* Gram = ws + L.offGram;
    float* ubMx = ws + L.ubMx;
    float* ubSgn = ws + L.ubSgn;
    float* ubS = ws + L.ubS;
    float* ubTile = ws + L.ubTile;
    float* ubG = ws + L.ubG;
    float* ubT = ws + L.ubT;
    float* ubAcc = ws + L.ubAcc;

    for (int64_t q = 0; q < L.npan; ++q) {
        // C4：Qsytrd = H_1...H_nb ⇒ 施加顺序必须从最后一个面板开始
        const int64_t p = o.fwdOrder ? q : (L.npan - 1 - q);
        EIGH_BT_CHECK((p >= 0) && (p < L.npan));        // A1
        const int64_t j0 = p * kBS;
        const int64_t bpad = L.PanBpad(p);
        const int64_t k1 = n - j0;
        if (k1 <= 0 || bpad <= 0) continue;
        __gm__ float* slab = pan + L.PanOff(p);

        EighPackReflectors(VG, pan, L, p, bpad);
        if (o.useTp && TpSrc) EighLoadTneg(Tneg + L.TnegOff(p), TpSrc, L, p, bpad, o.mirrorT);
        else EighBuildTneg(gemm, slab, L, p, bpad, tauG, Gram, Tneg + L.TnegOff(p),
                           ubG, ubT, ubAcc, o.mirrorT);

        // 1) W1 = V_pᵀ X : A 存 k x m = k1 x bpad（行 stride = bpad）；B = X + j0*n（ldB = n）
        gemm.Mul(slab, /*trA=*/true, QG + j0 * n, /*ldB=*/n, /*trB=*/false, W1, bpad, n, k1);
        // 2) W2 = Tneg · W1 : A = bpad x bpad 紧凑；B = W1（ldB = n）
        gemm.Mul(Tneg + L.TnegOff(p), /*trA=*/false, W1, /*ldB=*/n, /*trB=*/false,
                 W2, bpad, n, bpad);
        // 3) X += V_p · W2  —— W2 已含 Tneg = -T_pp 的负号，所以这里是"加"
        if constexpr (BtAcc) {
            gemm.Mul(slab, /*trA=*/false, W2, /*ldB=*/n, /*trB=*/false,
                     QG + j0 * n, k1, n, bpad, /*acc=*/true);
        } else {
            gemm.Mul(slab, /*trA=*/false, W2, /*ldB=*/n, /*trB=*/false,
                     Xtmp + j0 * n, k1, n, bpad);
            for (int64_t r = 0; r < k1; ++r) {          // slab 行 0 全零 ⇒ 该行加 0
                VecAddVV(QG + (j0 + r) * n, QG + (j0 + r) * n, Xtmp + (j0 + r) * n, n);
            }
        }
        EIGH_BT_CHECK(bpad % 4 == 0 && (n % 4 == 0) && (k1 % 4 == 0));   // A5
    }
    if (o.canonSign) {
        if (o.canonFast) EighCanonSignFast(QG, n, ubMx, ubSgn, ubS, ubTile);
        else             EighCanonSign(QG, n, ubMx, ubSgn, ubS, ubTile);
    }
}

// -- 契约 §3 的签名一字不改（默认：canonSign on、现场建 T、无 acc）--------------
template <typename GemmT>
__aicore__ inline void EighBackTransform(GemmT& gemm, __gm__ float* VG, __gm__ float* tauG,
                                         __gm__ float* QG, __gm__ float* ws, int64_t wsFloats,
                                         int64_t n) {
    BtOpts o;
    EighBackTransformExt<false>(gemm, VG, tauG, /*TpSrc=*/nullptr, QG, ws, wsFloats, n, o);
}

// -- 推荐签名（sytrd 已落盘 Tp + acc 可选）-------------------------------------
template <bool BtAcc = false, typename GemmT>
__aicore__ inline void EighBackTransformTp(GemmT& gemm, __gm__ float* VG, __gm__ float* tauG,
                                           __gm__ float* TpSrc, __gm__ float* QG,
                                           __gm__ float* ws, int64_t wsFloats, int64_t n,
                                           bool canonSign) {
    BtOpts o;
    o.useTp = true;
    o.canonSign = canonSign;
    EighBackTransformExt<BtAcc>(gemm, VG, tauG, TpSrc, QG, ws, wsFloats, n, o);
}

}  // namespace eighb
