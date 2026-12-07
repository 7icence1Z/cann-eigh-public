// [w522] hostsim 替身：lib/matmul/matmul_intf.h（真机为 CANN 的 matmul 高层接口）
//
// ★ 语义已对齐真机（w522 修正）：**转置标志必须真的生效**。
//   旧版把 SetTensorA/B 的 isTransposed 直接 (void) 掉，于是所有 `trA=true`
//   （靠 cube 转置落盘、y = Mprev^T v 这类）在 hostsim 上会**静默算错**，
//   而真机构建/回代（work\w521\ext\eigh_big_backtr.h L310/L450）已经在用 trA=true。
//   替身不忠实 ⇒ 本地产绿、真机才炸，正是本项目吃过的那类亏。
//
// 语义（与 kernel_operator.h 的同名替身逐条一致）：
//   SetOrgShape(orgM, orgN, A行stride, B行stride)     ← 4 参，同真机 orgKa/orgKb
//   trA=false: A 存 M×K，元素(i,kk) = A[i*ka + kk]      trA=true: A 存 K×M，= A[kk*ka + i]
//   trB=false: B 存 K×N，元素(kk,j) = B[kk*kb + j]      trB=true: B 存 N×K，= B[j*kb + kk]
//   C 恒紧凑：C(i,j) 落 C[i*orgN + j]；acc=true ⇒ C += A·B
//   HOSTSIM_MM_MODE: 0 = f32 精确（默认）1 = HF32 2 = 全零 3 = NaN
//   CrossCoreSetFlag / CrossCoreWaitFlag 空操作（主机侧无 AIC/AIV 分离）
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "kernel_operator.h"

namespace AscendC {
enum class CubeFormat { ND = 0, NZ = 1 };
}  // namespace AscendC

namespace matmul {

template <AscendC::TPosition pos, AscendC::CubeFormat fmt, typename T, bool isTrans = false>
struct MatmulType {
    static constexpr AscendC::TPosition position = pos;
    static constexpr AscendC::CubeFormat format = fmt;
    static constexpr bool trans = isTrans;
    using DType = T;
};

inline int HostsimMmMode() {
    const char* s = getenv("HOSTSIM_MM_MODE");
    return (s == nullptr) ? 0 : atoi(s);
}

// HF32：1-8-10，尾数保留 10 bit（抹掉低 13 bit）
inline float HostsimHf32(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    u &= 0xFFFFE000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}

// ---------------------------------------------------------------------------
// [w540] cube 调用仪表（纯加法，不改变任何数值行为）
//
//   动机：真机 per-IterateAll 实测 0.80 us（work\w522\c\REPORT_DC.md：126 次 = 101 us），
//   而 kernel 的语句计数模型**不含这一项**。要算准比值，必须拿到真实的 GEMM 次数。
//
//   用法（三选一，互不冲突）：
//     * 代码里直接调 HsCubeCalls() / HsCubeFlops() / HsCubeReset()
//     * 环境变量 HOSTSIM_MM_STATS=1  -> 进程退出时往 stderr 打一行汇总
//     * 环境变量 HOSTSIM_MM_TRACE=1  -> 每次 IterateAll 打一行形状
// ---------------------------------------------------------------------------
inline uint64_t& HsCubeCallsRef() { static uint64_t v = 0; return v; }
inline uint64_t& HsCubeFlopsRef() { static uint64_t v = 0; return v; }
inline uint64_t HsCubeCalls() { return HsCubeCallsRef(); }
inline uint64_t HsCubeFlops() { return HsCubeFlopsRef(); }
inline void HsCubeReset() { HsCubeCallsRef() = 0; HsCubeFlopsRef() = 0; }

inline bool HostsimEnvOn(const char* name) {
    const char* s = getenv(name);
    return s != nullptr && s[0] != '0';
}

inline void HostsimCubeStatsAtExit() {
    if (!HostsimEnvOn("HOSTSIM_MM_STATS")) { return; }
    fprintf(stderr, "[HsCube] calls=%llu flops=%llu\n",
            (unsigned long long)HsCubeCallsRef(), (unsigned long long)HsCubeFlopsRef());
}

inline void HostsimCubeNote(int64_t m, int64_t n, int64_t k, int trA, int trB, int mode) {
    ++HsCubeCallsRef();
    HsCubeFlopsRef() += (uint64_t)(2 * m * n * k);
    static bool once = []() { std::atexit(&HostsimCubeStatsAtExit); return true; }();
    (void)once;
    if (HostsimEnvOn("HOSTSIM_MM_TRACE")) {
        fprintf(stderr, "[HsCube] #%llu m=%lld n=%lld k=%lld trA=%d trB=%d mode=%d\n",
                (unsigned long long)HsCubeCallsRef(), (long long)m, (long long)n,
                (long long)k, trA, trB, mode);
    }
}


template <typename AType, typename BType, typename CType>
class MatmulImpl {
public:
    template <typename TT>
    void Init(const TT* t, AscendC::TPipe* p) { (void)t; (void)p; }
    void SetHF32(bool, int) {}
    void SetBias(bool) {}
    void SetSingleShape(int64_t m, int64_t n, int64_t k) { sm_ = m; sn_ = n; sk_ = k; }
    void SetOrgShape(int64_t M, int64_t N, int64_t Ka, int64_t Kb) {
        (void)M;
        orgN_ = N;
        ka_ = Ka;   // A 的行 stride
        kb_ = Kb;   // B 的行 stride
    }
    void SetTensorA(const AscendC::GlobalTensor<float>& g, bool t) { a_ = g; trA_ = t; }
    void SetTensorB(const AscendC::GlobalTensor<float>& g, bool t) { b_ = g; trB_ = t; }

    void IterateAll(const AscendC::GlobalTensor<float>& gC, bool enAtomic) {
        const int mode = HostsimMmMode();
        float* C = AscendC::HsRaw(gC);
        if (C == nullptr) { return; }
        // [w540] 计数：mode 2/3（全零/NaN 反面对照）也是真实调用，一并计入。
        HostsimCubeNote(sm_, sn_, sk_, (int)trA_, (int)trB_, mode);
        if (mode == 2) {
            for (int64_t i = 0; i < sm_ * sn_; ++i) { C[i] = 0.0f; }
            return;
        }
        if (mode == 3) {
            for (int64_t i = 0; i < sm_ * sn_; ++i) { C[i] = std::nanf(""); }
            return;
        }
        const float* A = AscendC::HsRaw(a_);
        const float* B = AscendC::HsRaw(b_);
        for (int64_t i = 0; i < sm_; ++i) {
            for (int64_t j = 0; j < sn_; ++j) {
                float acc = 0.0f;
                for (int64_t k = 0; k < sk_; ++k) {
                    float av = trA_ ? A[k * ka_ + i] : A[i * ka_ + k];
                    float bv = trB_ ? B[j * kb_ + k] : B[k * kb_ + j];
                    if (mode == 1) { av = HostsimHf32(av); bv = HostsimHf32(bv); }
                    acc += av * bv;
                }
                if (enAtomic) {
                    C[i * sn_ + j] += acc;
                } else {
                    C[i * sn_ + j] = acc;
                }
            }
        }
    }
    void End() {}

private:
    AscendC::GlobalTensor<float> a_;
    AscendC::GlobalTensor<float> b_;
    int64_t sm_ = 0;
    int64_t sn_ = 0;
    int64_t sk_ = 0;
    int64_t ka_ = 0;
    int64_t kb_ = 0;
    int64_t orgN_ = 0;
    bool trA_ = false;
    bool trB_ = false;
};

}  // namespace matmul

// 真机里是全局 namespace matmul（lib/matmul_intf.h），本仓库 kernel_operator.h 的替身
// 却在 AscendC::matmul 里。两边名字都给出去，调用点写 matmul::MatmulImpl 与
// AscendC::matmul::MatmulImpl 都能编 —— 免得再出“替身/真机命名空间不同”这种暗坑。
namespace AscendC {
namespace matmul {
using ::matmul::MatmulImpl;
using ::matmul::MatmulType;
}  // namespace matmul
}  // namespace AscendC

// 跨核事件：主机侧无 AIC/AIV 分离，空操作
template <int mode, AscendC::pipe_t pipe>
static inline void CrossCoreSetFlag(uint8_t flagId) { (void)flagId; }
static inline void CrossCoreWaitFlag(uint8_t flagId) { (void)flagId; }
