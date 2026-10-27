// ============================================================================
// 主机侧 AscendC 替身（W29-HOSTSIM）
//
// 目的：让 eigh kernel 的 .cpp **原样**在 PC 上用 g++ 编译并运行，从而把
// 「算法/数值是否正确」这件事从「上云提交」变成「本地秒级」。
//
// 为什么可行：kernel 里真正的物理内存访问只有 tf_get/tf_set 两个函数
// （内部就是 LocalTensor::GetValue/SetValue 或 __gm__ 指针下标），其余全是
// 普通 C++ 标量运算。AscendC 表面用到的符号总共只有：
//   __aicore__ / __gm__ / __global__ / GM_ADDR
//   LocalTensor / GlobalTensor / TBuf / TPipe / TPosition::VECCALC
//   DataCopyPad / DataCopyExtParams / DataCopyPadExtParams
//   SetFlag / WaitFlag / HardEvent(6 个值) / event_t / EVENT_ID0..7
//   AscendC::Axpy / AscendC::PRINTF
//   GetBlockIdx / GetBlockNum / GetSubBlockNum
//   KERNEL_TASK_TYPE_DEFAULT / KERNEL_TYPE_AIV_ONLY
//   REGISTER_TILING_DEFAULT / GET_TILING_DATA_WITH_STRUCT
//
// 语义约定：
//   * DataCopyPad 块内按 memcpy；多块仅支持32B对齐块，GM步长按字节、UB步长按32B
//   * SetFlag/WaitFlag 是空操作（单核顺序执行，无异步流水线）
//   * UB 容量仍然**强制检查** 196608 B —— 真机会报的越界，本地也要报
//   * float 运算用 x86 标量 float，与 Ascend float32 同为 IEEE-754 单精度
// ============================================================================
#pragma once

#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <cstring>

#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mutex>
#include <condition_variable>
#include <thread>

// ---------------------------------------------------------------- 修饰符
#define __aicore__
#define __gm__
#define __global__

using GM_ADDR = void*;

#define KERNEL_TASK_TYPE_DEFAULT(x)
#define KERNEL_TYPE_AIV_ONLY 0

// tiling 下发：主机侧直接把结构体指针当 tiling 缓冲
#define REGISTER_TILING_DEFAULT(T)
#define GET_TILING_DATA_WITH_STRUCT(T, var, tiling) \
    const T& var = *reinterpret_cast<const T*>(tiling);

namespace AscendC {

// ------------------------------------------------- workspace 系统保留区（真机约定）
// 真机：AscendC::GetUserWorkspace(ws) = g_sysWorkspaceReserved + RESERVED_WORKSPACE，
//       910B（__NPU_ARCH__ 2201）上 RESERVED_WORKSPACE = 16MB。
// hostsim 按同样布局开缓冲（见 host_main.cpp 的 kSysWsFloats），保证"忘了用
// GetUserWorkspace 就往基址写"这类平台专属 bug 在本机也能暴露。
#ifndef EIGH_SYS_WORKSPACE_BYTES
#define EIGH_SYS_WORKSPACE_BYTES (16u * 1024u * 1024u)
#endif

// [w51-par] 多核模拟：blockIdx/blockNum 是 thread_local，SyncAll 用真屏障。
//   hostsim 的 UB 是 Process 内的局部 TBuf/Pipe 对象 ⇒ 每个线程天然独立；
//   GM（A/W/V/workspace）是共享指针 ⇒ 跨核分片的读写真的会竞争，
//   并行路径的映射、屏障次数、竞态都能在 PC 上跑出来（而不只是盲等真机）。
struct McBarrier {
    std::mutex mu;
    std::condition_variable cv;
    int64_t n = 1;
    int64_t arrived = 0;
    int64_t generation = 0;
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        const int64_t gen = generation;
        if (++arrived == n) { arrived = 0; ++generation; cv.notify_all(); return; }
        while (gen == generation) cv.wait(lk);
    }
};
inline McBarrier*& McBarrierPtr() { static McBarrier* p = nullptr; return p; }
inline McBarrier& McBarrierObj() { static McBarrier b; return b; }
inline int64_t& McBlockIdx() { static thread_local int64_t v = 0; return v; }
inline int64_t& McBlockNum() { static thread_local int64_t v = 1; return v; }
// 主线程调用：blocks==1 时不装屏障（SyncAll 变空操作，等价旧行为）
inline void McSetBlocks(int64_t blocks) {
    McBarrier& b = McBarrierObj();
    b.n = blocks; b.arrived = 0; b.generation = 0;
    McBarrierPtr() = (blocks > 1) ? &b : nullptr;
}
inline void McSetThreadCtx(int64_t idx, int64_t num) { McBlockIdx() = idx; McBlockNum() = num; }

inline GM_ADDR& SysWorkspaceSlot() { static thread_local GM_ADDR g = nullptr; return g; }
inline void SetSysWorkspace(GM_ADDR workspace) { SysWorkspaceSlot() = workspace; }
inline GM_ADDR GetUserWorkspace(GM_ADDR workspace) {
    (void)workspace;
    return static_cast<char*>(SysWorkspaceSlot()) + (size_t)EIGH_SYS_WORKSPACE_BYTES;
}

// ---------------------------------------------------------------- 基础枚举
enum TPosition { VECCALC = 0, VECIN, VECOUT, A1, A2, B1, B2, CO1, CO2, TSCM };

enum class HardEvent {
    MTE2_S, MTE3_S, S_MTE2, S_MTE3, S_V, V_S, V_MTE3, MTE3_V, MTE2_V, V_MTE2,
    MTE1_MTE2, MTE1_MTE3
};
using event_t = int;

enum {
    EVENT_ID0 = 0, EVENT_ID1, EVENT_ID2, EVENT_ID3,
    EVENT_ID4, EVENT_ID5, EVENT_ID6, EVENT_ID7
};

// ---------------------------------------------------------------- 搬运参数
struct DataCopyExtParams {
    uint16_t blockCount;
    uint32_t blockLen;    // 字节
    uint32_t srcStride;
    uint32_t dstStride;
    uint32_t rsv;
    DataCopyExtParams() : blockCount(1), blockLen(0), srcStride(0), dstStride(0), rsv(0) {}
    DataCopyExtParams(uint16_t bc, uint32_t bl, uint32_t ss, uint32_t ds, uint32_t r)
        : blockCount(bc), blockLen(bl), srcStride(ss), dstStride(ds), rsv(r) {}
};

template <typename T>
struct DataCopyPadExtParams {
    bool isPad;
    int leftPadding;
    int rightPadding;
    T paddingValue;
    DataCopyPadExtParams() : isPad(false), leftPadding(0), rightPadding(0), paddingValue(T(0)) {}
    DataCopyPadExtParams(bool p, int l, int r, T v)
        : isPad(p), leftPadding(l), rightPadding(r), paddingValue(v) {}
};

// ---------------------------------------------------------------- 张量
class GmBase {
public:
    void* p_ = nullptr;
    int64_t n_ = 0;
};

template <typename T>
class GlobalTensor {
public:
    T* p_ = nullptr;
    int64_t n_ = 0;
    void SetGlobalBuffer(T* p, int64_t n) { p_ = p; n_ = n; }
    T* GetPtr() const { return p_; }
    int64_t GetSize() const { return n_; }
    GlobalTensor operator[](int64_t off) const {
        GlobalTensor r; r.p_ = p_ + off; r.n_ = n_ - off; return r;
    }
    T GetValue(int64_t off) const { return p_[off]; }
    void SetValue(int64_t off, T v) { p_[off] = v; }
};

template <typename T>
class LocalTensor {
public:
    T* p_ = nullptr;
    int64_t n_ = 0;
    LocalTensor() {}
    LocalTensor(T* p, int64_t n) : p_(p), n_(n) {}
    T* GetPtr() const { return p_; }
    int64_t GetSize() const { return n_; }
    T GetValue(int64_t off) const {
        if (off < 0 || off >= n_) { fprintf(stderr, "\n[UB-OOB] GetValue off=%lld n=%lld\n",
                                              (long long)off, (long long)n_); abort(); }
        return p_[off];
    }
    void SetValue(int64_t off, T v) {
        if (off < 0 || off >= n_) { fprintf(stderr, "\n[UB-OOB] SetValue off=%lld n=%lld base=%p\n",
                                              (long long)off, (long long)n_, (void*)p_); abort(); }
        p_[off] = v;
    }
    LocalTensor operator[](int64_t off) const {
        LocalTensor r; r.p_ = p_ + off; r.n_ = n_ - off; return r;
    }
};

// ---------------------------------------------------------------- UB 缓冲
static inline int64_t& UbAllocBytes() { static thread_local int64_t v = 0; return v; }
static inline int64_t& UbLimitBytes() { static int64_t v = 196608; return v; }  // EIGH_UB_SIZE
static inline void UbReset() { UbAllocBytes() = 0; }

template <TPosition pos>
class TBuf {
public:
    std::vector<float> store_;   // 统一按 float 分配，保证 4B 对齐
    int64_t bytes_ = 0;
    template <typename T>
    LocalTensor<T> Get() {
        LocalTensor<T> r(reinterpret_cast<T*>(store_.data()), (int64_t)store_.size());
        if (getenv("EIGH_LOG_UBUF") != nullptr) {
            std::fprintf(stderr, "[UBUF] base=%p floats=%lld bytes=%lld\n",
                         (void*)r.p_, (long long)r.n_, (long long)bytes_);
        }
        return r;
    }
};

class TPipe {
public:
    TPipe() {}
    // AscendC 的 InitBuffer 对同一 TBuf 只调一次；主机侧按字节扩容
    void InitBuffer(TBuf<TPosition::VECCALC>& b, size_t bytes) {
        b.bytes_ = (int64_t)bytes;
        {
            // [poison] 默认零填充（与原行为一致）；置 EIGH_UB_POISON 后填垃圾，
            //   用于检测"读取未初始化 UB"。真机 UB 内容是不确定的，本地零填充会掩盖这类 bug。
            float fill = 0.0f;
            const char* pz = getenv("EIGH_UB_POISON");
            if (pz != nullptr) {
                if (pz[0] == 'n' || pz[0] == 'N') fill = std::numeric_limits<float>::quiet_NaN();
                else if (pz[0] == 'b' || pz[0] == 'B') fill = 1.0e30f;
                else if (pz[0] != '0') fill = 1.0e30f;
            }
            b.store_.assign((bytes + sizeof(float) - 1) / sizeof(float) + 8, fill);
        }
        UbAllocBytes() += (int64_t)bytes;
        if (UbAllocBytes() > UbLimitBytes()) {
            std::fprintf(stderr,
                "[HOSTSIM][FATAL] UB 越界：累计 %lld B > 上限 %lld B\n",
                (long long)UbAllocBytes(), (long long)UbLimitBytes());
            std::fflush(stderr);
            std::abort();
        }
    }
};

// ---------------------------------------------------------------- 同步（空操作）
enum pipe_t { PIPE_V };
template <pipe_t pipe>
static inline void PipeBarrier() {}
template <HardEvent e>
static inline void SetFlag(event_t) {}
template <HardEvent e>
static inline void WaitFlag(event_t) {}

// ---------------------------------------------------------------- 向量原语
template <typename T>
static inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) {
    for (uint32_t i=0;i<count;++i) dst.GetPtr()[i]=a.GetPtr()[i]+b.GetPtr()[i];
}
template <typename T>
static inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) {
    for (uint32_t i=0;i<count;++i) dst.GetPtr()[i]=a.GetPtr()[i]-b.GetPtr()[i];
}
template <typename T>
static inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) {
    for (uint32_t i=0;i<count;++i) dst.GetPtr()[i]=a.GetPtr()[i]*b.GetPtr()[i];
}
template <typename T>
static inline void Duplicate(const LocalTensor<T>& dst, T value, uint32_t count) {
    for (uint32_t i=0;i<count;++i) dst.GetPtr()[i]=value;
}
template <typename T>
static inline void Axpy(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const T& scalar, uint32_t count) {
    T* d = dst.GetPtr();
    const T* s = src.GetPtr();
    for (uint32_t i = 0; i < count; ++i) d[i] = d[i] + s[i] * scalar;
}

template <typename T>
static inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const T& scalar, uint32_t count) {
    T* d = dst.GetPtr(); const T* s = src.GetPtr();
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] * scalar;
}

// ---------------------------------------------------------------- 搬运
template <typename T>
static inline void CopyRaw(T* dst, const T* src, uint32_t bytes) {
    std::memcpy((void*)dst, (const void*)src, (size_t)bytes);
}

// GM -> UB
template <typename T>
static inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                               const DataCopyExtParams& cp, const DataCopyPadExtParams<T>&) {
    if (cp.blockCount > 1 && cp.blockLen % 32 != 0) {
        std::fprintf(stderr, "[HOSTSIM][FATAL] multi-block DataCopyPad requires aligned blockLen\n");
        std::abort();
    }
    for (uint32_t i=0;i<cp.blockCount;++i)
        std::memcpy(reinterpret_cast<uint8_t*>(dst.GetPtr())+i*(cp.blockLen+cp.dstStride*32),
                    reinterpret_cast<const uint8_t*>(src.GetPtr())+i*(cp.blockLen+cp.srcStride),cp.blockLen);
}

// UB -> GM
template <typename T>
static inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                               const DataCopyExtParams& cp) {
    if (cp.blockCount > 1 && cp.blockLen % 32 != 0) {
        std::fprintf(stderr, "[HOSTSIM][FATAL] multi-block DataCopyPad requires aligned blockLen\n");
        std::abort();
    }
    for (uint32_t i=0;i<cp.blockCount;++i)
        std::memcpy(reinterpret_cast<uint8_t*>(dst.GetPtr())+i*(cp.blockLen+cp.dstStride),
                    reinterpret_cast<const uint8_t*>(src.GetPtr())+i*(cp.blockLen+cp.srcStride*32),cp.blockLen);
}

// GM -> UB（不带 pad 参数的重载，以防有调用点省略）
template <typename T>
static inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                               const DataCopyExtParams& cp) {
    DataCopyPad(dst, src, cp, DataCopyPadExtParams<T>());
}

// ---------------------------------------------------------------- 杂项
static inline int64_t GetBlockIdx() { return McBlockIdx(); }
static inline int64_t GetBlockNum() { return McBlockNum(); }
static inline int64_t GetSubBlockNum() { return 1; }

// [w51-par] 跨核屏障：单核（blocks==1）时是空操作；多核模拟时是真屏障。
//   计数按线程统计，用于核对「所有核执行的屏障次数一致」这一死锁前提。
inline int64_t& SyncAllCount() { static thread_local int64_t c = 0; return c; }
inline void SyncAll() {
    SyncAllCount() += 1;
    if (McBarrierPtr() != nullptr) McBarrierPtr()->wait();
}

static inline void PRINTF(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
}

}  // namespace AscendC
