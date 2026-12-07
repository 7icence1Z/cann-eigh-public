// ============================================================================
// 主机侧 AscendC 替身（W29-HOSTSIM）
//
// [w480-mixmap] 本地编译标记：kernel 侧据此把「MIX 的 blockIdx/subBlockIdx 映射」
//   换成恒等映射（hostsim 的 blockIdx 网格本来就只有 numBlocks 个，且没有 subblock）。
//   真机（CCE）编译不会定义这个宏，所以公式只在真机生效。
#ifndef ASCENDC_HOSTSIM
#define ASCENDC_HOSTSIM 1
#endif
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
// [w473] 追加（语义按 CANN 9.0 / 910B 核对，见下方各函数注释）：
//   WholeReduceSum / ReduceSum（Level 0 与 Level 2）、Compare / Compares / Select、
//   Sqrt / Abs / Reciprocal、Max / Min / Maxs / Mins，以及 CMPMODE / SELMODE 枚举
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
// [w477] 核类型分支宏（与 CANN 一致：宏自带括号，调用点写 `if ASCEND_IS_AIV { ... }`）。
//   主机侧只模拟 AIV（= w474 的默认任务类型），AIC 分支因此恒不执行；
//   MIX 下的跨核握手（CrossCoreSetFlag/WaitFlag）在替身里是空操作。
#define ASCEND_IS_AIV (true)
#define ASCEND_IS_AIC (false)

// tiling 下发：主机侧直接把结构体指针当 tiling 缓冲
#define REGISTER_TILING_DEFAULT(T)
#define GET_TILING_DATA_WITH_STRUCT(T, var, tiling) \
    const T& var = *reinterpret_cast<const T*>(tiling);

// ===== w380 hist counters: cnt[phase][field] =====
// 0=UBget 1=UBset 2=GMget 3=GMset 4=vecElems 5=vecOps
// 6..10 = call counts in length buckets 1-4 / 5-16 / 17-64 / 65-256 / >256
//
// ===== w508 每线程上下文槽表（多核模拟的正确性基础）=====
// 多核模式下「一个 AIV 核」= 一个 std::thread，每核必须有自己的一套
// UB 登记表 / UB 分配量 / 屏障计数 / blockIdx。
//
// 【为什么不用 `static thread_local`】（这是 w508 修的缺陷）
//   原实现 `static thread_local std::vector<HsUbRegion> v;` 语义上确实"每线程一份"，
//   但在本机 MinGW-w64 g++（-pthread -static，C:\mingw64\bin\g++.exe）下，
//   **thread_local 的带非平凡析构对象在 std::thread 退出时会破坏 CRT 堆**：
//   进程以 0xC0000374 (STATUS_HEAP_CORRUPTION) 静默退出（stderr 缓冲一起丢掉），
//   崩前踩坏别人的堆块时还会伪装成
//       [HOSTSIM][UB-OOB] ... 裸地址 ... 不在任何已登记 UB 区间内
//   这类**假越界**。最小复现：work/w508/tls_probe1..4.cpp，同编译器同参数下
//       thread_local std::vector<Region>            -> 100% 0xC0000374
//       thread_local std::vector<Region>* = new     -> exit 0
//       平凡析构 POD struct{Region a[256]; int n;}  -> exit 0
//       thread_local 标量                           -> exit 0
//   与是否 -static 无关（动态链接同样崩）⇒ 不是"并发写共享 vector"，是 TLS 析构机制。
//
// 【现在的划分（全部显式，无"注释糊过去"）】
//   * thread_local 只允许**平凡析构的标量**：下面 HsSlot() 的槽号、HsCtx() 的缓存指针。
//     二者都是常量初始化（= -1 / = nullptr）⇒ 无 guard 变量、无析构、无 atexit 登记，
//     因此完全不经过 TLS 析构路径。
//   * 所有可变状态放进程级槽表 g_hsCtx[]，**每个线程独占自己那一槽**：热路径零锁，
//     也不会出现两个线程写同一块内存。槽号分配只在首次取用时加一次 HsCtxMutex()。
//   * 跨线程共享的可变状态只剩 McBarrier（自带 mutex/cv，见下）。其它共享量都是
//     启动前由主线程写一次、之后只读（McBarrierPtr、UbLimitBytes）。
constexpr int HS_MC_MAX_THREADS = 512;   // 进程内最多模拟多少个核（超过直接 abort）

struct HsUbRegion {
    uintptr_t b;
    uintptr_t e;
};

// 一个线程（= 一个模拟核）的全部私有状态
struct HsThreadCtx {
    std::vector<HsUbRegion> ub;      // 本核 UB 区间登记表（TPipe::InitBuffer 建立）
    long long (*cnt)[11];            // 直方计数器 [phase][field]
    int phase;
    int64_t ubAllocBytes;
    int64_t syncAll;
    int64_t syncAllBarrier;
    int64_t dcci;
    int64_t crossSet;
    int64_t crossWait;
    GM_ADDR sysWorkspace;
    int64_t blockIdx;
    int64_t blockNum;
};

inline std::mutex& HsCtxMutex() { static std::mutex m; return m; }
// 槽表本身是**静态存储**（进程退出时由主线程析构，不走 TLS 析构路径）。
inline HsThreadCtx* g_hsCtx[HS_MC_MAX_THREADS] = {};
inline int g_hsCtxUsed = 0;

inline HsThreadCtx& HsCtx();

// 取/分配本线程的槽号（幂等）。返回的 thread_local 是平凡析构标量。
inline int HsSlot() {
    static thread_local int s = -1;             // 常量初始化 ⇒ 无 guard、无析构
    if (s >= 0) return s;
    std::lock_guard<std::mutex> lk(HsCtxMutex());
    if (g_hsCtxUsed >= HS_MC_MAX_THREADS) {
        std::fprintf(stderr, "[HOSTSIM][FATAL] 多核模拟线程数超过上限 %d（HS_MC_MAX_THREADS）\n",
                     HS_MC_MAX_THREADS);
        std::fflush(stderr);
        std::abort();
    }
    HsThreadCtx* c = new HsThreadCtx();          // 永不 delete：每核一份，进程内一直用到退出
    c->cnt = new long long[128][11]();           // 值初始化 ⇒ 全 0
    c->phase = 0;
    c->ubAllocBytes = 0;
    c->syncAll = 0;
    c->syncAllBarrier = 0;
    c->dcci = 0;
    c->crossSet = 0;
    c->crossWait = 0;
    c->sysWorkspace = nullptr;
    c->blockIdx = 0;
    c->blockNum = 1;
    s = g_hsCtxUsed;
    g_hsCtx[g_hsCtxUsed++] = c;
    return s;
}

// 本线程上下文。指针缓存在 thread_local 指针里（平凡析构）⇒ 热路径只有一次 TLS 读。
// 注意 g_hsCtx[i] 是不同数组元素（C++ 视作不同内存位置），别的线程只写自己那格，
// 因此并发读彼此安全；g_hsCtxUsed 只在持锁者里读写。
inline HsThreadCtx& HsCtx() {
    static thread_local HsThreadCtx* c = nullptr;
    if (c == nullptr) c = g_hsCtx[HsSlot()];
    return *c;
}

// 直方计数器默认**不累加**：唯一消费者是 host_main 结尾的 [PHASE] 报表，
//   而它只在 EIGH_PHASE_STATS 非空时打印。HsAdd/HsVec 在每次 UB 访问/向量原语上
//   都会被调用，无条件累加要给热路径付一次 TLS 读 ⇒ 实测 blocks=1 慢 58%。
//   打开 EIGH_PHASE_STATS 后计数与修前完全等价（每核各记各的，报表时求和）。
inline bool HsStatsOn() {
    static const bool on = (std::getenv("EIGH_PHASE_STATS") != nullptr);
    return on;
}
static inline void HsAdd(int k, long long n) {
    if (!HsStatsOn()) return;
    HsThreadCtx& c = HsCtx();
    c.cnt[c.phase][k] += n;
}
static inline void HsVec(long long count) {
    if (!HsStatsOn()) return;
    HsThreadCtx& c = HsCtx();
    c.cnt[c.phase][5] += 1;
    c.cnt[c.phase][4] += count;
    const int b = (count <= 4) ? 6 : (count <= 16) ? 7 : (count <= 64) ? 8 : (count <= 256) ? 9 : 10;
    c.cnt[c.phase][b] += 1;
}

// host_main 的 EIGH_PHASE_STATS 汇总：必须把**所有**已绑定槽加起来，
// 不能只读当前（主）线程那一份 —— 多核时主线程一次 UB 访问都没做。
inline long long HsCntTotal(int k, int f) {
    long long s = 0;
    const int used = g_hsCtxUsed;
    for (int i = 0; i < used; ++i)
        if (g_hsCtx[i] != nullptr) s += g_hsCtx[i]->cnt[k][f];
    return s;
}

namespace AscendC {

// ------------------------------------------------- workspace 系统保留区（真机约定）
// 真机：AscendC::GetUserWorkspace(ws) = g_sysWorkspaceReserved + RESERVED_WORKSPACE，
//       910B（__NPU_ARCH__ 2201）上 RESERVED_WORKSPACE = 16MB。
// hostsim 按同样布局开缓冲（见 host_main.cpp 的 kSysWsFloats），保证"忘了用
// GetUserWorkspace 就往基址写"这类平台专属 bug 在本机也能暴露。
#ifndef EIGH_SYS_WORKSPACE_BYTES
#define EIGH_SYS_WORKSPACE_BYTES (16u * 1024u * 1024u)
#endif

// [w51-par] 多核模拟：blockIdx/blockNum 每核私有，SyncAll 用真屏障。
//   [w508] 每核私有状态一律走下面的槽表（HsThreadCtx），**不用** thread_local 存
//   带堆资源的对象 —— MinGW 下那会破坏 CRT 堆（见文件头 w508 说明）。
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
// McBarrier 是全进程**唯一**跨线程共享的可变状态：屏障对象自带 mutex/cv，
// 指针由主线程在 spawn 之前写一次、之后所有核只读（线程创建即 happens-before 边）。
inline McBarrier*& McBarrierPtr() { static McBarrier* p = nullptr; return p; }
inline McBarrier& McBarrierObj() { static McBarrier b; return b; }
// blockIdx/blockNum 是**每核私有**（原为 thread_local 标量，现进槽表）
inline int64_t& McBlockIdx() { return HsCtx().blockIdx; }
inline int64_t& McBlockNum() { return HsCtx().blockNum; }
// 主线程调用：blocks==1 时不装屏障（SyncAll 变空操作，等价旧行为）
inline void McSetBlocks(int64_t blocks) {
    McBarrier& b = McBarrierObj();
    b.n = blocks; b.arrived = 0; b.generation = 0;
    McBarrierPtr() = (blocks > 1) ? &b : nullptr;
}
inline void McSetThreadCtx(int64_t idx, int64_t num) { McBlockIdx() = idx; McBlockNum() = num; }

inline GM_ADDR& SysWorkspaceSlot() { return HsCtx().sysWorkspace; }
inline void SetSysWorkspace(GM_ADDR workspace) { SysWorkspaceSlot() = workspace; }
inline GM_ADDR GetUserWorkspace(GM_ADDR workspace) {
    (void)workspace;
    return static_cast<char*>(SysWorkspaceSlot()) + (size_t)EIGH_SYS_WORKSPACE_BYTES;
}

// ---------------------------------------------------------------- 基础枚举
enum TPosition { VECCALC = 0, VECIN, VECOUT, A1, A2, B1, B2, CO1, CO2, TSCM, GM };

enum class HardEvent {
    MTE2_S, MTE3_S, S_MTE2, S_MTE3, S_V, V_S, V_MTE3, MTE3_V, MTE2_V, V_MTE2,
    MTE1_MTE2, MTE1_MTE3, MTE2_MTE3, MTE3_MTE2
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
    // [2026-10-29] CANN 9.0 device 侧 GlobalTensor **没有** GetPtr()（w475 真机编译错）。
    //   故意 delete，让内核代码在本地就编不过；hostsim 内部请用 HsRaw()。
    T* GetPtr() const = delete;
    int64_t GetSize() const { return n_; }
    GlobalTensor operator[](int64_t off) const {
        GlobalTensor r; r.p_ = p_ + off; r.n_ = n_ - off; return r;
    }
    T GetValue(int64_t off) const { HsAdd(2, 1); return p_[off]; }
    void SetValue(int64_t off, T v) { HsAdd(3, 1); p_[off] = v; }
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
    // [w490] 真机 LocalTensor::GetPhyAddr()（kernel_tensor.h:157-158）返回 UB 裸地址；
    //   官方 TransDataTo5HD 的「地址数组」形态就是靠它构造 uint64_t List[16]（见 cheevj_her2k 的
    //   reinterpret_cast<uint64_t>(src[...].GetPhyAddr())）。主机侧返回普通指针即可。
    T* GetPhyAddr() const { return p_; }
    // [w549-apramp] 真机 LocalTensor::ReinterpretCast<U>() 是纯位模式重解释（不做任何运算）。
    //   参考库有 4 处真实提交在用同一形态（见 work\w549\apramp\REPORT.md 第 1 节）。
    //   ★ 本地替身：真身上述 shim 里从来没有（本工程源码从未用过它），加它只是为了
    //     让 w549\apramp 候选包在本地能编过。不改变任何既有算子的行为。
    template <typename U> LocalTensor<U> ReinterpretCast() const {
        LocalTensor<U> r;
        r.p_ = reinterpret_cast<U*>(p_);
        r.n_ = (n_ * static_cast<int64_t>(sizeof(T))) / static_cast<int64_t>(sizeof(U));
        return r;
    }
    T GetValue(int64_t off) const {
        HsAdd(0, 1);
        if (off < 0 || off >= n_) { fprintf(stderr, "\n[UB-OOB] GetValue off=%lld n=%lld\n",
                                              (long long)off, (long long)n_); abort(); }
        return p_[off];
    }
    void SetValue(int64_t off, T v) {
        HsAdd(1, 1);
        if (off < 0 || off >= n_) { fprintf(stderr, "\n[UB-OOB] SetValue off=%lld n=%lld base=%p\n",
                                              (long long)off, (long long)n_, (void*)p_); abort(); }
        p_[off] = v;
    }
    LocalTensor operator[](int64_t off) const {
        LocalTensor r; r.p_ = p_ + off; r.n_ = n_ - off; return r;
    }
};

// [2026-10-29] hostsim 内部取裸指针用（真机上 GlobalTensor 没有 GetPtr()）。
template <typename T> inline T* HsRaw(const GlobalTensor<T>& t) { return t.p_; }
template <typename T> inline T* HsRaw(const LocalTensor<T>& t) { return t.p_; }

// ---------------------------------------------------------------- UB 地址登记（w490）
// TransDataTo5HD 在真机上只接受**裸地址**（uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE]，
// 来自 GetPhyAddr()）；仿真器必须把地址还原成指针，而裸指针没有 LocalTensor::GetSize()
// 可用于越界检查。所以这里在 TPipe::InitBuffer 时登记每块 UB 缓冲的字节区间：
// 任何落不进任何登记区间的地址（含跨缓冲越界）一律立刻 abort —— 这正是「pad 算错一格」
// 这类缺陷在本地唯一能被抓到的机会。
// [w508] 每核一套 UB 区间表：数据在槽表里（HsThreadCtx::ub），**不是** thread_local 对象。
//   原实现是 `static thread_local std::vector<HsUbRegion> v;`，语义对但会在
//   MinGW-w64 下破坏 CRT 堆（详见文件头 w508 说明）。
//   注意：本表**只**属于当前线程 ⇒ 别的核的 UB 地址在这里依然判为越界，
//   跨核地址泄漏仍然会被抓成 UB-OOB（严格性不变）。
static inline std::vector<HsUbRegion>& HsUbRegions() {
    return HsCtx().ub;
}
static inline void HsUbRegister(void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    const uintptr_t b = (uintptr_t)p;
    HsUbRegions().push_back({b, b + bytes});
}
static inline bool HsUbCovered(const void* p, size_t bytes) {
    if (p == nullptr) return false;
    const uintptr_t a = (uintptr_t)p;
    const uintptr_t z = a + bytes;
    if (z < a) return false;                          // 溢出
    for (size_t i = 0; i < HsUbRegions().size(); ++i) {
        const HsUbRegion& r = HsUbRegions()[i];
        if (a >= r.b && z <= r.e) return true;
    }
    return false;
}
static inline void HsUbCheckRaw(const void* p, size_t bytes, const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    if (getenv("EIGH_LOG_UBUF") != nullptr) {
        std::fprintf(stderr, "[UBREG] check p=%p bytes=%llu regions=%llu\n", p,
                     (unsigned long long)bytes, (unsigned long long)HsUbRegions().size());
        for (size_t i = 0; i < HsUbRegions().size(); ++i) {
            std::fprintf(stderr, "[UBREG]   %llu: [%p, %p)\n", (unsigned long long)i,
                         (void*)HsUbRegions()[i].b, (void*)HsUbRegions()[i].e);
        }
    }
    if (!HsUbCovered(p, bytes)) {        std::fprintf(stderr,
                     "\n[HOSTSIM][UB-OOB] %s: 裸地址 %p (+%llu B) 不在任何已登记 UB 区间内\n"
                     "  已登记区间数=%llu（区间由 TPipe::InitBuffer 建立）\n",
                     who, p, (unsigned long long)bytes, (unsigned long long)HsUbRegions().size());
        std::fflush(stderr);
        std::abort();
    }
}
// 原始地址 → 指针（并做对齐/区间检查）
template <typename T>
static inline T* HsAddrAs(uint64_t addr, size_t bytes, const char* who) {
    if (addr % 32u != 0u) {                       // 真机：操作数起始地址需 32B 对齐
        std::fprintf(stderr,
                     "\n[HOSTSIM][FATAL] %s: 地址 0x%llx 不是 32B 对齐（真机要求 32 字节对齐）\n",
                     who, (unsigned long long)addr);
        std::fflush(stderr);
        std::abort();
    }
    T* p = reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
    HsUbCheckRaw(p, bytes, who);
    return p;
}

// ---------------------------------------------------------------- UB 缓冲
static inline int64_t& UbAllocBytes() { return HsCtx().ubAllocBytes; }   // 每核私有
// EIGH_UB_SIZE 是常量：改成按值返回，避免"共享的非 const static"这一隐患。
static inline int64_t UbLimitBytes() { return 196608; }
static inline void UbReset() { UbAllocBytes() = 0; }

// ===== [w571y_ublayout] UB 占用探针（只加在本目录的副本里；算子语义零改动）=====
//   量「声明量 / 实际写入量 / 剩余量」三件东西，并给出每块缓冲在 UB 虚拟地址空间里的
//   分配顺序与偏移（真机 TPipe::InitBuffer 按申请顺序、32 B 粒度顺序下发）。
struct HsUbMeta {
    void*    base;        // Get<T>() 返回的起点（32B 对齐）
    int64_t  declared;    // 声明的字节数（InitBuffer 实参）
    int64_t  registered;  // 登记进 HsUbRegions 的字节数（32B 上取整）
    int      order;       // 第几次 InitBuffer（0 起）
    int64_t  virtRaw;     // 虚拟 UB 偏移：之前所有 declared 之和
    int64_t  virt32;      // 虚拟 UB 偏移：之前所有 roundup32(declared) 之和
    int64_t  slack;       // 超出 registered 的 slack 字节（std::vector 多分配的那段）
    int64_t  elems;       // Get<T>() 时的元素数（-1 = 还没 Get）
    int64_t  esize;       // sizeof(T)
};
static inline std::vector<HsUbMeta>& HsUbMetaList() {
    static std::vector<HsUbMeta> v;
    return v;
}
// 金丝雀 0x2E5B1A3F（≈1.245e-11）。内核绝不会写出这个位模式 ⇒ 未被写过的 float 与它
//   逐位相等；被写过必然不等。用于「实际写入最远地址」测量。
static const uint32_t HS_UB_CANARY_BITS = 0x2E5B1A3Fu;
static inline float HsUbCanary() { float f; std::memcpy(&f, &HS_UB_CANARY_BITS, 4); return f; }
static inline bool HsUbCanaryOn() { return getenv("HS_UB_CANARY") != nullptr; }
static inline int64_t& HsUbVirtRaw() { static int64_t v = 0; return v; }
static inline int64_t& HsUbVirt32() { static int64_t v = 0; return v; }

template <TPosition pos>
class TBuf {
public:
    // [w571y_ublayout] 用 new 出来且**永不释放**的 vector 承载 UB 数据：
    //   原来的值语义 vector 在 kernel 返回时随 TBuf 一起析构，宿主侧事后再扫金丝雀就变成了
    //   读已释放内存（实测 tQb 那块已被复用清零，得出假的『整块被写满』结论）。
    //   改成裸指针 + 故意泄漏：生命周期覆盖到 main 的报表，内容与数值行为完全不变。
    std::vector<float>* storeP_ = nullptr;   // 统一按 float 分配；真实起点见 Base()（32B 对齐）
    int64_t off_ = 0;            // 相对 store_.data() 的 float 偏移，用来做 32B 对齐
    int64_t bytes_ = 0;
    int64_t hsId_ = -1;          // [w571y_ublayout] HsUbMetaList 下标
    // [w490] 真机 UB 的每块缓冲起点都是 32B（一个 DataBlock）对齐的；仿真器原来的起点是
    //   std::vector 的堆地址，只保证 4/8/16B 对齐 ⇒ 凡是「地址 % 32」敏感的原语
    //   （TransDataTo5HD 的地址数组、GetPhyAddr 手工拼地址）本地行为会和真机不同。
    //   这里多分配一段、把可用起点推到 32B 边界，并对齐检查才有意义。
    float* Base() { return storeP_->data() + off_; }
    template <typename T>
    LocalTensor<T> Get() {
        // [w490] 元素数按 InitBuffer 申请的**字节数**折算（原来误用 store_.size()，
        //   那对 float 恰好成立，对 uint16_t/uint32_t/uint8_t 全错）。
        const int64_t n = (int64_t)(bytes_ / (int64_t)sizeof(T));
        LocalTensor<T> r(reinterpret_cast<T*>(Base()), n);
        if (hsId_ >= 0) {
            HsUbMetaList()[(size_t)hsId_].elems = n;
            HsUbMetaList()[(size_t)hsId_].esize = (int64_t)sizeof(T);
        }
        if (getenv("EIGH_LOG_UBUF") != nullptr) {
            std::fprintf(stderr, "[UBUF] base=%p elems=%lld bytes=%lld\n",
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
        const int64_t hsVirtRaw = HsUbVirtRaw();
        const int64_t hsVirt32  = HsUbVirt32();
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
            if (HsUbCanaryOn()) fill = HsUbCanary();          // [w571y_ublayout]
            b.storeP_ = new std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float) + 16, fill);
        }
        // [w490] 32B 对齐的可用起点（多分配的尾部当 slack，不计入 UB 配额）
        {
            const uintptr_t raw = (uintptr_t)b.storeP_->data();
            const uintptr_t pad = (32u - (raw % 32u)) % 32u;      // float 对齐 ⇒ 必是 4 的倍数
            b.off_ = (int64_t)(pad / sizeof(float));
        }
        // [w490] 登记 UB 区间：TransDataTo5HD 的裸地址形态要靠它做越界检查
        // [w508] 登记的**必须是真机意义上的合法区间**：InitBuffer(bytes) 在真机上是按
        //   32B (DataBlock) 粒度分配的 ⇒ 合法上界 = roundup(bytes, 32)。
        //   原实现登记成 `store_.size() - off_`（= bytes + 64 - pad），等于给每块缓冲
        //   白送最多 ~60 B 的"合法尾巴"：**读超出缓冲末端不足 60B 时会被静默放过**（假绿）。
        //   w508/stress/ub_check_selftest.cpp 的 case=in 就是这条漏检的最小证据
        //   （修前 "RESULT=WRONGLY-PASSED"，修后 UB-OOB abort）。没放宽任何检查：
        //   这正是把区间收紧到与真机一致，合法的尾块 32B 访问仍然通过（case=ok）。
        {
            size_t regBytes = ((bytes + 31u) / 32u) * 32u;        // 32B 粒度上取整
            const size_t cap = (size_t)(b.storeP_->size() - (size_t)b.off_) * sizeof(float);
            if (regBytes > cap) regBytes = cap;                   // 不越过真实分配
            HsUbRegister((void*)b.Base(), regBytes);
        }
        UbAllocBytes() += (int64_t)bytes;
        if (UbAllocBytes() > UbLimitBytes()) {
            std::fprintf(stderr,
                "[HOSTSIM][FATAL] UB 越界：累计 %lld B > 上限 %lld B\n",
                (long long)UbAllocBytes(), (long long)UbLimitBytes());
            std::fflush(stderr);
            std::abort();
        }
        {   // [w571y_ublayout] 记账：分配顺序 / 虚拟偏移 / 声明字节 / 登记字节
            HsUbMeta m;
            m.base      = (void*)b.Base();
            m.declared  = (int64_t)bytes;
            m.registered = (int64_t)(((bytes + 31u) / 32u) * 32u);
            m.order     = (int)HsUbMetaList().size();
            m.virtRaw   = hsVirtRaw;
            m.virt32    = hsVirt32;
            m.slack     = (int64_t)((size_t)(b.storeP_->size() - (size_t)b.off_) * sizeof(float) - (size_t)m.registered);
            m.elems     = -1;
            m.esize     = 0;
            b.hsId_     = m.order;
            HsUbMetaList().push_back(m);
            HsUbVirtRaw() += (int64_t)bytes;
            HsUbVirt32()  += (int64_t)(((bytes + 31u) / 32u) * 32u);
        }
    }
};

// ---------------------------------------------------------------- 同步（空操作）
enum pipe_t { PIPE_V, PIPE_ALL, PIPE_FIX, PIPE_MTE2, PIPE_MTE3, PIPE_S };
template <pipe_t pipe>
static inline void PipeBarrier() {}
template <HardEvent e>
static inline void SetFlag(event_t) {}
template <HardEvent e>
static inline void WaitFlag(event_t) {}


// ===== [w571y_ublayout] 函数入口计数（var_fns 版本用）=====
struct HsFnEnt { const char* name; long long cnt; };
static inline std::vector<HsFnEnt>& HsFnTable() { static std::vector<HsFnEnt> v; return v; }
static inline void HsFnHit(const char* name) {
    std::vector<HsFnEnt>& v = HsFnTable();
    for (size_t i = 0; i < v.size(); ++i)
        if (v[i].name == name) { v[i].cnt += 1; return; }
    HsFnEnt e{name, 1};
    v.push_back(e);
}

// [w571y_ublayout] 返回已被写过的缓冲区位掩码（bit i = order i），仅金丝雀模式有效
static inline int HsUbTouchedMask() {
    int mask = 0;
    const std::vector<HsUbMeta>& v = HsUbMetaList();
    const float can = HsUbCanary();
    for (size_t i = 0; i < v.size(); ++i) {
        const float* b = (const float*)(uintptr_t)v[i].base;
        const int64_t tot = (v[i].registered + v[i].slack) / 4;
        for (int64_t k = 0; k < tot; ++k)
            if (b[k] != can) { mask |= (1 << v[i].order); break; }
    }
    return mask;
}

// ===== [w571y_ublayout] 探针计数器：只给 var_probe 用（原 kernel 不引用）=====
static inline long long* HsProbeArr() { static long long v[16] = {0}; return v; }
static inline void HsProbeAdd(int id, long long d) {
    if (id >= 0 && id < 16) HsProbeArr()[id] += d;
}
static inline long long HsProbeGet(int id) { return (id >= 0 && id < 16) ? HsProbeArr()[id] : -1; }
// HS_NO_ZERO_LOOP=1 ⇒ var_probe 跳过 :7575 的 n^2 清零（A/B 用）
static inline bool HsNoZeroLoop() {
    static const bool v = (getenv("HS_NO_ZERO_LOOP") != nullptr);
    return v;
}

// ===== [w571y_ublayout] 便宜但完整的越界哨：Level-2 count 版原语全部过这一道 =====
//   原 shim 只给「带 mask/repeatParams 的那一族」和一小部分 Level-2 加了 HsUbRange，
//   Axpy/Muls/Adds/Add/Sub/Mul/Div/Duplicate/MulAddDst 这些主力原语**不做任何检查**
//   （越界读、越界写都会静默落到堆上的别的缓冲区）。本副本补上，仅本目录生效。
//   EIGH_NO_UB_CHECK=1 可整体关掉（与原 shim 口径一致）。
// 找到 p 落在哪块 UB 缓冲里（按 base 精确匹配），nullptr = 不是本表任何一块。
static inline HsUbMeta* HsUbOwnerOf(const void* p) {
    for (size_t i = 0; i < HsUbMetaList().size(); ++i)
        if (HsUbMetaList()[i].base == p) return &HsUbMetaList()[i];
    return nullptr;
}
// p 落在哪块缓冲的 [base, base+declared) 里（允许 p 是内部偏移）。
static inline HsUbMeta* HsUbOwnerContains(const void* p) {
    const char* c = (const char*)p;
    for (size_t i = 0; i < HsUbMetaList().size(); ++i) {
        const char* b = (const char*)HsUbMetaList()[i].base;
        if (c >= b && c < b + HsUbMetaList()[i].declared) return &HsUbMetaList()[i];
    }
    return nullptr;
}
template <typename T>
static inline void HsSizeChk(const LocalTensor<T>& t, uint64_t count, const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    if ((int64_t)count > t.GetSize()) {
        std::fprintf(stderr, "\n[HOSTSIM][UB-OOB] %s: count=%llu but tensor has %lld elems (base=%p)\n",
                     who, (unsigned long long)count, (long long)t.GetSize(), (void*)t.p_);
        std::fflush(stderr);
        std::abort();
    }
    // 末端越界哨（跨缓冲）：p_ + count*sizeof(T) 必须落在其所属缓冲的 declared 之内
    if (count == 0) return;
    const char* end = (const char*)t.p_ + (size_t)count * sizeof(T);
    HsUbMeta* o = HsUbOwnerContains((const void*)t.p_);
    if (o == nullptr) {
        std::fprintf(stderr, "\n[HOSTSIM][UB-CROSS] %s: src/base %p not inside any UB buffer (count=%llu)\n",
                     who, (void*)t.p_, (unsigned long long)count);
        std::fflush(stderr);
        std::abort();
    }
    if (end > (const char*)o->base + o->declared) {
        std::fprintf(stderr,
            "\n[HOSTSIM][UB-OVEREND] %s: write/read [%p,%p) crosses the END of buffer ord=%d "
            "(declared=%lld B, overshoot=%lld B; buffer base=%p)\n",
            who, (void*)t.p_, (void*)end, o->order, (long long)o->declared,
            (long long)(end - ((const char*)o->base + o->declared)), o->base);
        std::fflush(stderr);
        std::abort();
    }
}

// ---------------------------------------------------------------- 向量原语
template <typename T>
static inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Add"); HsSizeChk(a,count,"Add"); HsSizeChk(b,count,"Add");
    for (uint32_t i=0;i<count;++i) HsRaw(dst)[i]=HsRaw(a)[i]+HsRaw(b)[i];
}
template <typename T>
static inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Sub"); HsSizeChk(a,count,"Sub"); HsSizeChk(b,count,"Sub");
    for (uint32_t i=0;i<count;++i) HsRaw(dst)[i]=HsRaw(a)[i]-HsRaw(b)[i];
}
template <typename T>
static inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Mul"); HsSizeChk(a,count,"Mul"); HsSizeChk(b,count,"Mul");
    for (uint32_t i=0;i<count;++i) HsRaw(dst)[i]=HsRaw(a)[i]*HsRaw(b)[i];
}
// [w392] AscendC 标准二元向量原语 Div(dst,a,b,count)：本仓库此前没有变体用到向量除法，
//   替身缺失。真机上是 vdiv 指令（单指令 64 lane），这里按 f32 逐元素除实现。
template <typename T>
static inline void Div(const LocalTensor<T>& dst, const LocalTensor<T>& a,
                       const LocalTensor<T>& b, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Div"); HsSizeChk(a,count,"Div"); HsSizeChk(b,count,"Div");
    for (uint32_t i=0;i<count;++i) HsRaw(dst)[i]=HsRaw(a)[i]/HsRaw(b)[i];
}
template <typename T>
static inline void Duplicate(const LocalTensor<T>& dst, T value, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Duplicate");
    for (uint32_t i=0;i<count;++i) HsRaw(dst)[i]=value;
}

// [w549-apramp] AscendC 高阶 API ArithProgression(dstLocal, firstValue, diffValue, count)
//   官方文档位置：Ascend C 算子开发接口 / 5.高阶API / 5.9 索引操作 / 5.9.1 ArithProgression
//   语义：dst[i] = firstValue + i*diffValue，i ∈ [0, count)。真机由向量单元一条指令产出
//   整段等差数列（不是 count 条标量写）。
//   ★ 本 shim 此前没有这个 API（本工程源码从未用过它）。加它是为了让 w549\apramp 候选包
//     在本地能编过闸门 —— 它证明的是「表内容相同」，**不证明**候选包在真 CANN 头下可编译、
//     也不证明 A2 硬件执行它不触发设备异常。报告里已把这一条单列为未验证项。
//   写入走向量路径（HsVec + 裸写），**不**经过 LocalTensor::SetValue ⇒ 不计入标量 SET 计数
//   （与真机一致：真机是向量单元写 UB，不占标量访存）。
//   4 处真实提交的调用形态与文件:行见 work\w549\apramp\REPORT.md 第 1 节。
template <typename T>
static inline void ArithProgression(const LocalTensor<T>& dstLocal, const T& firstValue,
                                    const T& diffValue, int32_t count) {
    HsVec(count);
    HsSizeChk(dstLocal,(uint64_t)count,"ArithProgression");
    T* d = HsRaw(dstLocal);
    for (int32_t i = 0; i < count; ++i) d[i] = static_cast<T>(firstValue + diffValue * i);
}
template <typename T>
static inline void Axpy(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const T& scalar, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Axpy"); HsSizeChk(src,count,"Axpy");
    T* d = HsRaw(dst);
    const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = d[i] + s[i] * scalar;
}

// [w502] AscendC 标准原语 MulAddDst(dst, src0, src1, count) = dst += src0*src1。
//   官方判别依据：cheevj 参考实现 src/cgetrf/kernel/getf2.hpp:132 在 float32 上就用它
//   （`MulAddDst(workLocal, colLocalReal[..], colLocalImag[..], blockM-k)`，count 是**元素数**）；
//   声明位置 kernel_operator_vec_binary_intf.h:253-255。w502 变体依赖它，此前共享替身缺失。
//
//   ⚠ 语义按 **先乘后加、两次舍入** 实现（与 Mul→tmp 再 Add 逐位相同）。
//   真机是否融合成单次舍入的 FMA **未验证**；如果融合，末位会与这里不同。
//   实测依据：w502 真机 12/12 Pass 且判据余量极大（n≤16 残差 1e-6 对阈值 5e-3）。
template <typename T>
static inline void MulAddDst(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                             const LocalTensor<T>& src1, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"MulAddDst"); HsSizeChk(src0,count,"MulAddDst"); HsSizeChk(src1,count,"MulAddDst");
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    for (uint32_t i = 0; i < count; ++i) d[i] = d[i] + a[i] * b[i];
}

// ---------------------------------------------------------------- BinaryRepeatParams
// [w599] 高维切分形式 MulAddDst(dst, src0, src1, mask, repeatTime, repeatParams)。
//   官方结构体（kernel_struct_binary.h）语义：
//     *BlkStride = 单次迭代内相邻 DataBlock 的地址步长
//     *RepStride = 相邻迭代间同一 DataBlock 的地址步长
//   单位都是 **DataBlock = 32 B**（float 即 8 个元素）。
//   ⇒ RepStride = 0 时每次迭代读**同一块** —— 这就是广播；这是 w599 想用的机制。
//   mask 是**单次迭代**的运算元素数（官方示例：mask=64, repeatTime=4 ⇒ 共 256 个）。
//
//   ⚠ 本替身是按**文档语义**逐元素实现的，不是对硬件的测量。若我读错了文档，
//     这里只会验证我自己的读法。**stride=0 是否被真机接受，仍须真机判决。**
struct BinaryRepeatParams {
    __aicore__ BinaryRepeatParams() {}
    __aicore__ BinaryRepeatParams(const uint8_t dstBlkStrideIn, const uint8_t src0BlkStrideIn,
                                  const uint8_t src1BlkStrideIn, const uint8_t dstRepStrideIn,
                                  const uint8_t src0RepStrideIn, const uint8_t src1RepStrideIn)
        : dstBlkStride(dstBlkStrideIn), src0BlkStride(src0BlkStrideIn),
          src1BlkStride(src1BlkStrideIn), dstRepStride(dstRepStrideIn),
          src0RepStride(src0RepStrideIn), src1RepStride(src1RepStrideIn) {}
    uint32_t blockNumber = 8;
    uint8_t dstBlkStride = 1;
    uint8_t src0BlkStride = 1;
    uint8_t src1BlkStride = 1;
    uint8_t dstRepStride = 8;
    uint8_t src0RepStride = 8;
    uint8_t src1RepStride = 8;
    bool repeatStrideMode = false;
    bool strideSizeMode = false;
};

template <typename T>
static inline void MulAddDst(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                             const LocalTensor<T>& src1, uint64_t mask, uint8_t repeatTime,
                             const BinaryRepeatParams& rp) { HsVec(mask * repeatTime);
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    const uint32_t blk = static_cast<uint32_t>(32 / sizeof(T));   // 每 DataBlock 元素数
    for (uint32_t it = 0; it < repeatTime; ++it) {
        for (uint64_t e = 0; e < mask; ++e) {
            const uint32_t q  = static_cast<uint32_t>(e) / blk;
            const uint32_t of = static_cast<uint32_t>(e) % blk;
            const uint32_t di = (it * rp.dstRepStride  + q * rp.dstBlkStride)  * blk + of;
            const uint32_t ai = (it * rp.src0RepStride + q * rp.src0BlkStride) * blk + of;
            const uint32_t bi = (it * rp.src1RepStride + q * rp.src1BlkStride) * blk + of;
            d[di] = d[di] + a[ai] * b[bi];
        }
    }
}

// [vT] 高维切分形式（Level-0）Add(dst, src0, src1, mask, repeatTimes, repeatParams)。
//   与下面的 Sub / 上面的 MulAddDst 用**同一条地址公式**（blk = 32B 的元素数）：
//     元素 e 在第 it 个 repeat、第 q 个 DataBlock、块内偏移 of  =>
//       下标 = (it*RepStride + q*BlkStride)*blk + of
//   => src0RepStride = 0                 每个 repeat 重读同一条向量（广播）
//      src1BlkStride = 0 + src1RepStride=1 每个 repeat 只读 1 个 DataBlock，逐 repeat 前进一块
//      dstRepStride  = 8                 每个 repeat 前进 8 个 DataBlock = 一行 64 float
//   ★ 这不是新语义：同一形状（src0RepStride=0 / src1BlkStride=0 / src1RepStride=1）在内核
//     L3959 的 MulAddDst 上已经过真机 12/12 验过；本替身只是给 Add 补上同一个重载。
//   ★ hostsim 能验证「寻址数学对不对」（会真的按 stride 走），但**不能**验证真机是否接受
//     这组 stride 组合 —— 后者必须靠一次真机 A/B。
template <typename T>
static inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                       const LocalTensor<T>& src1, uint64_t mask, uint8_t repeatTimes,
                       const BinaryRepeatParams& rp) { HsVec(mask * repeatTimes);
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    const uint32_t blk = static_cast<uint32_t>(32 / sizeof(T));   // 每 DataBlock 元素数
    for (uint32_t it = 0; it < repeatTimes; ++it) {
        for (uint64_t e = 0; e < mask; ++e) {
            const uint32_t q  = static_cast<uint32_t>(e) / blk;
            const uint32_t of = static_cast<uint32_t>(e) % blk;
            const uint32_t di = (it * rp.dstRepStride  + q * rp.dstBlkStride)  * blk + of;
            const uint32_t ai = (it * rp.src0RepStride + q * rp.src0BlkStride) * blk + of;
            const uint32_t bi = (it * rp.src1RepStride + q * rp.src1BlkStride) * blk + of;
            d[di] = a[ai] + b[bi];
        }
    }
}

// [w602c] 高维切分形式（Level-0）Sub(dst, src0, src1, mask, repeatTimes, repeatParams)。
//   真实头文件声明（本机没装 CANN 工具链，无法逐字引原文；行号取自仓库内已核过原文的
//   重建文档 CANNJudge-总库\01-核心资产\eigh工程\work\recon\api_reference.md:130-144）：
//     include/basic_api/kernel_operator_vec_binary_intf.h
//       97-99   Sub(dst, src0, src1, uint64_t mask[], const uint8_t repeatTimes, const BinaryRepeatParams&)
//       102-104 Sub(dst, src0, src1, uint64_t mask,   const uint8_t repeatTimes, const BinaryRepeatParams&)
//       115-116 Sub(dst, src0, src1, const int32_t& calCount)                      ← Level-2（本 shim 已有）
//   mask = **单个 repeat 的元素数**（counter 模式；fp32 满 repeat = 64）。
//   地址算术（与 MulAddDst 的 repeat 形式同一条公式）：元素 e 在第 it 个 repeat、第 q 个
//   DataBlock、块内偏移 of 处 ⇒ 下标 = (it*RepStride + q*BlkStride)*blk + of，单位 DataBlock=32B。
//   ⇒ RepStride = 0 ⇒ 每个 repeat 读同一块 = 广播（vendor 用法：ops-blas
//      ascend_antiquant_impl.h:149-152 用 src1RepStride=0 做 Mul；见 work\w596\ASCEND_IDIOMS.md §0）。
//   ⚠ 这份替身是按**文档语义**逐元素实现，不是硬件测量；stride=0 与 counter-mask 形态在真机上
//     的接受度仍须一次真机判决（详见 work\w602\V8C_REPORT.md 的「未验证项」）。
template <typename T>
static inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                       const LocalTensor<T>& src1, uint64_t mask, uint8_t repeatTimes,
                       const BinaryRepeatParams& rp) { HsVec(mask * repeatTimes);
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    const uint32_t blk = static_cast<uint32_t>(32 / sizeof(T));   // 每 DataBlock 元素数
    for (uint32_t it = 0; it < repeatTimes; ++it) {
        for (uint64_t e = 0; e < mask; ++e) {
            const uint32_t q  = static_cast<uint32_t>(e) / blk;
            const uint32_t of = static_cast<uint32_t>(e) % blk;
            const uint32_t di = (it * rp.dstRepStride  + q * rp.dstBlkStride)  * blk + of;
            const uint32_t ai = (it * rp.src0RepStride + q * rp.src0BlkStride) * blk + of;
            const uint32_t bi = (it * rp.src1RepStride + q * rp.src1BlkStride) * blk + of;
            d[di] = a[ai] - b[bi];
        }
    }
}

// ------------------------------------------------------- [w609] 补三个 Level-0 重载
//   为什么现在补：w599/w602 已经为 Add / Sub / MulAddDst 声明了 Level-0（mask + repeatTimes
//   + *RepeatParams）替身，本节沿用**同一条地址公式**（见上面 Sub 的注释）：
//     元素 e 在第 it 个 repeat、第 q 个 DataBlock、块内偏移 of 处
//     ⇒ 下标 = (it*RepStride + q*BlkStride)*blk + of，单位 DataBlock = 32 B
//   真机声明位置（与 Add/Sub 同族，CANN 9.0）：
//     include/basic_api/kernel_operator_vec_binary_intf.h         Max / Mul 的 Level-0
//     include/basic_api/kernel_operator_vec_binary_scalar_intf.h  Muls 的 Level-0
//     include/basic_api/utils/kernel_struct_unary.h               struct UnaryRepeatParams
//   ⚠ 与 Add/Sub 的替身一样：这只验证「寻址数学对不对」，**不验证真机是否接受**这类
//     counter-mask + stride 组合。w609 的用法（多行归约树 / srcRepStride=0 广播 /
//     mask 小于一行的逐行拷贝）都还需要一次真机 A/B 才能当结论用。
struct UnaryRepeatParams {
    __aicore__ UnaryRepeatParams() {}
    __aicore__ UnaryRepeatParams(const uint8_t dstBlkStrideIn, const uint8_t srcBlkStrideIn,
                                 const uint8_t dstRepStrideIn, const uint8_t srcRepStrideIn)
        : dstBlkStride(dstBlkStrideIn), srcBlkStride(srcBlkStrideIn),
          dstRepStride(dstRepStrideIn), srcRepStride(srcRepStrideIn) {}
    uint32_t blockNumber = 8;
    uint8_t dstBlkStride = 1;
    uint8_t srcBlkStride = 1;
    uint8_t dstRepStride = 8;
    uint8_t srcRepStride = 8;
    bool repeatStrideMode = false;
    bool strideSizeMode = false;
};

template <typename T>
static inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                       const LocalTensor<T>& src1, uint64_t mask, uint8_t repeatTimes,
                       const BinaryRepeatParams& rp) { HsVec(mask * repeatTimes);
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    const uint32_t blk = static_cast<uint32_t>(32 / sizeof(T));
    for (uint32_t it = 0; it < repeatTimes; ++it) {
        for (uint64_t e = 0; e < mask; ++e) {
            const uint32_t q  = static_cast<uint32_t>(e) / blk;
            const uint32_t of = static_cast<uint32_t>(e) % blk;
            const uint32_t di = (it * rp.dstRepStride  + q * rp.dstBlkStride)  * blk + of;
            const uint32_t ai = (it * rp.src0RepStride + q * rp.src0BlkStride) * blk + of;
            const uint32_t bi = (it * rp.src1RepStride + q * rp.src1BlkStride) * blk + of;
            d[di] = a[ai] * b[bi];
        }
    }
}

template <typename T>
static inline void Max(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                       const LocalTensor<T>& src1, uint64_t mask, uint8_t repeatTimes,
                       const BinaryRepeatParams& rp) { HsVec(mask * repeatTimes);
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    const uint32_t blk = static_cast<uint32_t>(32 / sizeof(T));
    for (uint32_t it = 0; it < repeatTimes; ++it) {
        for (uint64_t e = 0; e < mask; ++e) {
            const uint32_t q  = static_cast<uint32_t>(e) / blk;
            const uint32_t of = static_cast<uint32_t>(e) % blk;
            const uint32_t di = (it * rp.dstRepStride  + q * rp.dstBlkStride)  * blk + of;
            const uint32_t ai = (it * rp.src0RepStride + q * rp.src0BlkStride) * blk + of;
            const uint32_t bi = (it * rp.src1RepStride + q * rp.src1BlkStride) * blk + of;
            d[di] = (a[ai] > b[bi]) ? a[ai] : b[bi];
        }
    }
}

// Muls 的 Level-0：mask 是单 repeat 的**元素数**（counter 模式），所以不必是 8 的倍数，
//   例如 mask = 15 + repeat = 15 就是「逐行只拷前 15 个 lane」的整块拷贝（w609 镜像拷贝）。
template <typename T>
static inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const T& scalar, uint64_t mask, uint8_t repeatTimes,
                        const UnaryRepeatParams& rp) { HsVec(mask * repeatTimes);
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    const uint32_t blk = static_cast<uint32_t>(32 / sizeof(T));
    for (uint32_t it = 0; it < repeatTimes; ++it) {
        for (uint64_t e = 0; e < mask; ++e) {
            const uint32_t q  = static_cast<uint32_t>(e) / blk;
            const uint32_t of = static_cast<uint32_t>(e) % blk;
            const uint32_t di = (it * rp.dstRepStride + q * rp.dstBlkStride) * blk + of;
            const uint32_t si = (it * rp.srcRepStride + q * rp.srcBlkStride) * blk + of;
            d[di] = s[si] * scalar;
        }
    }
}

template <typename T>
static inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const T& scalar, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Muls"); HsSizeChk(src,count,"Muls");
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] * scalar;
}

// [w396] AscendC 标准一元向量原语 Adds(dst,src,scalar,count) = vadds 单指令：
//   本仓库此前没有变体用到它，替身缺失（同 w392 的 Div）。真机单指令 64 lane，
//   这里按 f32 逐元素加实现。
template <typename T>
static inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const T& scalar, uint32_t count) { HsVec(count);
    HsSizeChk(dst,count,"Adds"); HsSizeChk(src,count,"Adds");
    T* d = HsRaw(dst); const T* s = HsRaw(src);
    for (uint32_t i = 0; i < count; ++i) d[i] = s[i] + scalar;
}

// ============================================================================
// [w473] 补齐的向量原语：归约 / 比较选择 / 一元·二元算术
//
// 语义按 CANN 9.0（asc-devkit master；目标机型 910B = Atlas A2 = __NPU_ARCH__ 2201）
// 逐个核对过官方头文件与文档，参考位置写在各函数上方：
//   include/basic_api/kernel_operator_vec_reduce_intf.h        + impl/..._reduce_intf_impl.h
//   include/basic_api/kernel_operator_vec_cmpsel_intf.h
//   include/basic_api/kernel_operator_vec_unary_intf.h
//   include/basic_api/kernel_operator_vec_binary_intf.h / _binary_scalar_intf.h
//   impl/basic_api/utils/kernel_utils_mode.h:123/132   枚举 CMPMODE / SELMODE
//   impl/basic_api/utils/kernel_utils_constants.h     ONE_REPEAT_BYTE_SIZE = 256
//
// 只实现 **Level 2（tensor 前 n 个数据 / count 版）**；归约额外实现 Level 0。
// 未实现的 Level 0 重载（mask + repeatTime + *RepeatParams）**故意不声明**：
// 调用点会编译报错，而不是静默算错（"本地过、真机挂"是这里最大的风险）。
// ============================================================================

// 一个 repeat 固定 256B；1 个 DataBlock = 32B。fp32 ⇒ 8 元素/Block、64 元素/repeat。
template <typename T> static inline int32_t HsElemsPerBlock()  { return (int32_t)(32 / sizeof(T)); }
template <typename T> static inline int32_t HsElemsPerRepeat() { return (int32_t)(256 / sizeof(T)); }

// UB 越界检查（沿用 EIGH_NO_UB_CHECK 开关）。**不累加 HsCnt**：0/1 号计数器统计的是
// 「标量 UB 访问」（真机 2.15–2.70ns，本机 ~50ns），向量指令的元素读写不应污染它。
template <typename T>
static inline void HsUbRange(const LocalTensor<T>& t, int64_t off, int64_t need, const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    if (off < 0 || need < 0 || off + need > t.GetSize()) {
        std::fprintf(stderr, "\n[HOSTSIM][UB-OOB] %s: need [%lld,%lld) but tensor has %lld\n",
                     who, (long long)off, (long long)(off + need), (long long)t.GetSize());
        std::fflush(stderr);
        std::abort();
    }
}

// 「同一 repeat 内二叉树累加」= 相邻两两相加（pairwise halving）：
// 64 → 32 → 16 → 8 → 4 → 2 → 1，共 6 层，与真机 reduce 指令的合并树形一致。
// 各层元素在栈上原地压缩（w <= i 恒成立，安全）。n > 256 时退化为堆。
template <typename T>
static inline T HsTreeSum(const T* p, int32_t n) {
    if (n <= 0) return T(0);
    T small[256];
    std::vector<T> big;
    T* a = small;
    if (n > 256) { big.assign(p, p + n); a = big.data(); }
    else { for (int32_t i = 0; i < n; ++i) a[i] = p[i]; }
    int32_t cur = n;
    while (cur > 1) {
        int32_t w = 0;
        for (int32_t i = 0; i + 1 < cur; i += 2) a[w++] = a[i] + a[i + 1];
        if (cur & 1) a[w++] = a[cur - 1];
        cur = w;
    }
    return a[0];
}

// 取一个 repeat 内参与计算的元素（按元素索引升序，最多 cap 个）。
//   repBase     : 该 repeat 在 src 中的起始元素偏移（= r * srcRepStride 个 DataBlock）
//   srcBlkStride: 迭代**内** DataBlock 步长，单位 32B（高维切分语义）
//   selCount    : mask 连续模式的元素个数；传 -1 表示走逐 bit 模式（用 bitMask）
//   bitMask     : 逐 bit 模式 mask 数组，最多 2 个 uint64_t（fp32 只用 [0]，64 bit）
// 元素到物理位置的映射：e → repBase + (e/epb)*srcBlkStride*epb + (e%epb)
template <typename T>
static inline int32_t HsGatherRepeat(const LocalTensor<T>& src, int64_t repBase,
                                     int32_t srcBlkStride, int32_t selCount,
                                     const uint64_t* bitMask, T* out, int32_t cap,
                                     const char* who) {
    const int32_t epb = HsElemsPerBlock<T>();
    const int32_t epr = HsElemsPerRepeat<T>();
    int32_t m = 0;
    for (int32_t e = 0; e < epr && m < cap; ++e) {
        if (selCount >= 0) { if (e >= selCount) break; }
        else {
            const int32_t wd = e >> 6;
            if (wd >= 2) break;                       // mask[] 只有 128 bit
            if (((bitMask[wd] >> (e & 63)) & 1ULL) == 0) continue;
        }
        const int64_t pos = repBase + (int64_t)(e / epb) * srcBlkStride * epb + (e % epb);
        HsUbRange(src, pos, 1, who);
        out[m++] = HsRaw(src)[pos];
    }
    return m;
}

// ---------------------------------------------------------------- 归约
// 【WholeReduceSum】官方已标注 "has been updated, please use ReduceRepeat instead"，
// 但 CANN 9.0 仍提供（legacy 形态）。语义 = ReduceRepeat<SUM>：
//   **每个 repeat 各自出一个 partial sum**，写到 dst[r*dstRepStride]。
//   dstRepStride 单位 = dst 元素字节数（SUM 情况下即"个元素"）。
// 参考：impl/basic_api/kernel_operator_vec_reduce_intf_impl.h:723 / :815
//       docs/zh/api/.../reduction_compute/ReduceRepeat.md（"结果按顺序写入目标地址"）
template <typename T>
static inline void HsWholeReduceSumImpl(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                        int32_t selCount, const uint64_t* bitMask,
                                        const int32_t repeatTime, const int32_t dstRepStride,
                                        const int32_t srcBlkStride, const int32_t srcRepStride,
                                        const char* who) {
    if (repeatTime <= 0) return;
    const int32_t epr = HsElemsPerRepeat<T>();
    std::vector<T> buf((size_t)epr);
    for (int32_t r = 0; r < repeatTime; ++r) {
        const int64_t repBase = (int64_t)r * srcRepStride * HsElemsPerBlock<T>();
        const int32_t m = HsGatherRepeat<T>(src, repBase, srcBlkStride, selCount, bitMask,
                                            buf.data(), epr, who);
        const int64_t dpos = (int64_t)r * dstRepStride;
        HsUbRange(dst, dpos, 1, who);
        HsRaw(dst)[dpos] = HsTreeSum<T>(buf.data(), m);
    }
    HsVec((long long)repeatTime * epr);
}

template <typename T, bool isSetMask = true>
static inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                  const int32_t mask, const int32_t repeatTime,
                                  const int32_t dstRepStride, const int32_t srcBlkStride,
                                  const int32_t srcRepStride) {
    HsWholeReduceSumImpl<T>(dst, src, mask, nullptr, repeatTime, dstRepStride,
                            srcBlkStride, srcRepStride, "WholeReduceSum(mask:int32)");
}
template <typename T, bool isSetMask = true>
static inline void WholeReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                  const uint64_t mask[], const int32_t repeatTime,
                                  const int32_t dstRepStride, const int32_t srcBlkStride,
                                  const int32_t srcRepStride) {
    HsWholeReduceSumImpl<T>(dst, src, -1, mask, repeatTime, dstRepStride,
                            srcBlkStride, srcRepStride, "WholeReduceSum(mask:bit)");
}

// 【ReduceSum / Level 0】高维切分：A2 上采用「方式二」——
//   repeat 内二叉树累加，**repeat 间也按二叉树累加** ⇒ 只有一个 dst[0] = 全部元素和。
//   sharedTmpBuffer 在真机用于存第一轮 partial（方式二需要空间，见文档公式），
//   本地直接把 partial 放栈/堆上，不读写 sharedTmpBuffer。
// 参考：kernel_operator_vec_reduce_intf_impl.h:1428 附近 + dav_c220/..._reduce_impl.h:426
//       ReduceImplFirstStep/SecondStep（第一轮 partials → 树形二次归约）
template <typename T>
static inline void HsReduceSumL0Impl(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                     int32_t selCount, const uint64_t* bitMask,
                                     const int32_t repeatTime, const int32_t srcRepStride,
                                     const char* who) {
    if (repeatTime <= 0) { HsUbRange(dst, 0, 1, who); HsRaw(dst)[0] = T(0); return; }
    const int32_t epr = HsElemsPerRepeat<T>();
    std::vector<T> buf((size_t)epr);
    std::vector<T> partials((size_t)repeatTime);
    for (int32_t r = 0; r < repeatTime; ++r) {
        const int64_t repBase = (int64_t)r * srcRepStride * HsElemsPerBlock<T>();
        const int32_t m = HsGatherRepeat<T>(src, repBase, 1, selCount, bitMask,
                                            buf.data(), epr, who);
        partials[(size_t)r] = HsTreeSum<T>(buf.data(), m);
    }
    HsUbRange(dst, 0, 1, who);
    HsRaw(dst)[0] = HsTreeSum<T>(partials.data(), repeatTime);
    HsVec((long long)repeatTime * epr);
}

template <typename T, bool isSetMask = true>
static inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                             const LocalTensor<T>& sharedTmpBuffer, const int32_t mask,
                             const int32_t repeatTime, const int32_t srcRepStride) {
    (void)sharedTmpBuffer;
    HsReduceSumL0Impl<T>(dst, src, mask, nullptr, repeatTime, srcRepStride, "ReduceSum(mask:int32)");
}
template <typename T, bool isSetMask = true>
static inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                             const LocalTensor<T>& sharedTmpBuffer, const uint64_t mask[],
                             const int32_t repeatTime, const int32_t srcRepStride) {
    (void)sharedTmpBuffer;
    HsReduceSumL0Impl<T>(dst, src, -1, mask, repeatTime, srcRepStride, "ReduceSum(mask:bit)");
}

// 【ReduceSum / Level 2】前 n 个数据：A2 上采用「方式一」——
//   repeat 内二叉树累加，**repeat 间按顺序累加**；sharedTmpBuffer 完全不被使用
//   （文档："方式一：传入任意大小的 sharedTmpBuffer，不会被使用"）。
//   真机实现把 count 拆成 body(=count/64 个完整 repeat) + tail(=count%64)，
//   两段各自归约成标量后再加一次，这里照搬该分解（便于与真机逐 ulp 对齐）。
// 参考：kernel_operator_vec_reduce_intf_impl.h:1428（ReduceSum Level2, 2201 path）
template <typename T, bool isSetMask = true>
static inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                             const LocalTensor<T>& sharedTmpBuffer, const int32_t count) {
    (void)sharedTmpBuffer;
    const char* who = "ReduceSum(count)";
    if (count <= 0) { HsUbRange(dst, 0, 1, who); HsRaw(dst)[0] = T(0); return; }
    HsUbRange(src, 0, (int64_t)count, who);
    const int32_t epr = HsElemsPerRepeat<T>();
    const int32_t bodyReps = count / epr;
    std::vector<T> buf((size_t)epr);
    T acc = T(0);
    bool has = false;
    for (int32_t r = 0; r < bodyReps; ++r) {
        const int32_t m = HsGatherRepeat<T>(src, (int64_t)r * epr, 1, epr, nullptr,
                                            buf.data(), epr, who);
        const T part = HsTreeSum<T>(buf.data(), m);
        acc = has ? (acc + part) : part;          // 方式一：repeat 间顺序累加
        has = true;
    }
    const int32_t tail = count - bodyReps * epr;
    if (tail > 0) {
        const int32_t m = HsGatherRepeat<T>(src, (int64_t)bodyReps * epr, 1, tail, nullptr,
                                            buf.data(), epr, who);
        const T tsum = HsTreeSum<T>(buf.data(), m);
        acc = has ? (acc + tsum) : tsum;
    }
    HsUbRange(dst, 0, 1, who);
    HsRaw(dst)[0] = acc;
    HsVec(count);
}

// ---------------------------------------------------------------- 比较 / 选择
// 枚举定义与 impl/basic_api/utils/kernel_utils_mode.h:123 / :132 完全一致。
enum class CMPMODE : uint8_t {
    LT = 0,
    GT,
    EQ,
    LE,
    GE,
    NE,
};
enum class SELMODE : uint8_t {
    VSEL_CMPMASK_SPR = 0,
    VSEL_TENSOR_SCALAR_MODE,
    VSEL_TENSOR_TENSOR_MODE,
};

// 比较结果按 bit 打包进 dst（LocalTensor<uint8_t>）：
//   第 i 个 bit ↔ 第 i 个元素，落在 dst[i>>3] 的 (1 << (i&7))，即**字节内 LSB 在前**、
//   字节按元素序递增。该排布由官方 Compares 文档 256 元素示例反解逐 bit 验证过。
// ⚠ 官方约束：count 个元素所占空间必须 256B 对齐（fp32 ⇒ count 为 64 的倍数）。
//   真机上**未对齐的尾部元素不参与计算**；这里同样向下取整到 64 的倍数并告警，
//   保证「本地算错 == 真机算错」。
template <typename T, typename U>
static inline void HsCompareCommon(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                                   const LocalTensor<T>& src1, const T s1, const bool useScalar,
                                   CMPMODE cmpMode, int32_t count, const char* who) {
    const int32_t epr = HsElemsPerRepeat<T>();
    const int32_t proc = (count / epr) * epr;
    if (count > 0 && proc != count) {
        std::fprintf(stderr,
            "\n[HOSTSIM][WARN] %s: count=%d 不是 %d 的整数倍（%d 元素 = 256B 对齐要求），"
            "尾部 %d 个元素按真机语义不参与计算\n",
            who, count, epr, epr, count - proc);
        std::fflush(stderr);
    }
    if (proc <= 0) return;
    HsUbRange(src0, 0, (int64_t)proc, who);
    if (!useScalar) HsUbRange(src1, 0, (int64_t)proc, who);
    const int32_t nbytes = proc / 8;
    HsUbRange(dst, 0, (int64_t)nbytes, who);
    U* d = HsRaw(dst);
    for (int32_t i = 0; i < nbytes; ++i) d[i] = (U)0;
    const T* a = HsRaw(src0);
    const T* b = useScalar ? nullptr : HsRaw(src1);
    for (int32_t i = 0; i < proc; ++i) {
        const T y = useScalar ? s1 : b[i];
        bool r;
        switch (cmpMode) {
            case CMPMODE::LT: r = (a[i] <  y); break;
            case CMPMODE::GT: r = (a[i] >  y); break;
            case CMPMODE::EQ: r = (a[i] == y); break;
            case CMPMODE::LE: r = (a[i] <= y); break;
            case CMPMODE::GE: r = (a[i] >= y); break;
            case CMPMODE::NE: r = (a[i] != y); break;
            default:          r = false;       break;   // 非法 cmpMode ⇒ 全 0（真机同样无定义）
        }
        if (r) d[i >> 3] = (U)(d[i >> 3] | (U)(1u << (i & 7)));
    }
    HsVec(proc);
}

// 参考：include/basic_api/kernel_operator_vec_cmpsel_intf.h:92 Compare / :155 Compares
template <typename T, typename U>
static inline void Compare(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                           const LocalTensor<T>& src1, CMPMODE cmpMode, uint32_t count) {
    HsCompareCommon<T, U>(dst, src0, src1, T(0), false, cmpMode, (int32_t)count, "Compare");
}
template <typename T, typename U>
static inline void Compares(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                            const T src1Scalar, CMPMODE cmpMode, uint32_t count) {
    HsCompareCommon<T, U>(dst, src0, src0, src1Scalar, true, cmpMode, (int32_t)count, "Compares");
}
// 便利重载（shim 专有）：真机另有泛型 Compares(const T2&,const T3&,const T4&,CMPMODE,uint32_t)
// 可吃 Compares(mask, x, 0, ...) 这类**整型字面量**；缺了它本地会编译失败而真机能过。
// 传 float 时上面那个精确匹配优先，绝无二义 ⇒ 不会改变任何数值结果。
template <typename T, typename U>
static inline void Compares(const LocalTensor<U>& dst, const LocalTensor<T>& src0,
                            const double src1Scalar, CMPMODE cmpMode, uint32_t count) {
    HsCompareCommon<T, U>(dst, src0, src0, (T)src1Scalar, true, cmpMode, (int32_t)count, "Compares");
}

// 选择规则（模式 0/1/2 的差别只在 selMask 的**消耗方式**）：
//   selMask 比特位 = 1 ⇒ 取 src0；= 0 ⇒ 取 src1（模式 1 的 src1 是标量）。
//   模式 0 (VSEL_CMPMASK_SPR)：有效位数 256/sizeof(T)，多轮迭代**复用同一段** selMask
//                              ⇒ 元素 i 用 bit (i % 64)；
//   模式 1/2：每轮用 256/sizeof(T) 位、多轮**连续消耗** ⇒ 元素 i 用 bit i。
// 参考：docs/zh/api/.../compare_and_select/Select.md:48-56
//       include/.../kernel_operator_vec_cmpsel_intf.h:228（模式 0/2）、:277（模式 1）
template <typename T, typename U>
static inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                          const LocalTensor<T>& src0, const LocalTensor<T>& src1,
                          SELMODE selMode, uint32_t count) {
    const char* who = "Select(tensor)";
    HsUbRange(selMask, 0, (int64_t)((count + 7) / 8), who);
    HsUbRange(src0, 0, (int64_t)count, who);
    HsUbRange(src1, 0, (int64_t)count, who);
    HsUbRange(dst, 0, (int64_t)count, who);
    const int32_t epr = HsElemsPerRepeat<T>();
    const U* mk = HsRaw(selMask);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    T* d = HsRaw(dst);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t bi = (selMode == SELMODE::VSEL_CMPMASK_SPR)
                               ? (int32_t)(i % (uint32_t)epr) : (int32_t)i;
        const bool bit = (bool)((mk[bi >> 3] >> (bi & 7)) & 1u);
        d[i] = bit ? a[i] : b[i];
    }
    HsVec(count);
}
template <typename T, typename U>
static inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                          const LocalTensor<T>& src0, T src1, SELMODE selMode, uint32_t count) {
    const char* who = "Select(scalar)";
    HsUbRange(selMask, 0, (int64_t)((count + 7) / 8), who);
    HsUbRange(src0, 0, (int64_t)count, who);
    HsUbRange(dst, 0, (int64_t)count, who);
    const int32_t epr = HsElemsPerRepeat<T>();
    const U* mk = HsRaw(selMask);
    const T* a = HsRaw(src0);
    T* d = HsRaw(dst);
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t bi = (selMode == SELMODE::VSEL_CMPMASK_SPR)
                               ? (int32_t)(i % (uint32_t)epr) : (int32_t)i;
        const bool bit = (bool)((mk[bi >> 3] >> (bi & 7)) & 1u);
        d[i] = bit ? a[i] : src1;
    }
    HsVec(count);
}
// 便利重载（shim 专有，理由同 Compares 的 double 版本）：
//   Select(dst, mask, src0, 0, SELMODE::VSEL_TENSOR_SCALAR_MODE, n) 里的整型字面量
template <typename T, typename U>
static inline void Select(const LocalTensor<T>& dst, const LocalTensor<U>& selMask,
                          const LocalTensor<T>& src0, const double src1, SELMODE selMode,
                          uint32_t count) {
    Select(dst, selMask, src0, (T)src1, selMode, count);
}

// ---------------------------------------------------------------- 一元 / 二元算术
// 参考：include/basic_api/kernel_operator_vec_unary_intf.h:218 Abs / :284 Reciprocal / :388 Sqrt
//       include/basic_api/kernel_operator_vec_binary_intf.h:314 Max / :356 Min
//       include/basic_api/kernel_operator_vec_binary_scalar_intf.h:311 Maxs / :402 Mins
// 精度说明：Sqrt/Abs 与 x86 标量同指令，逐 bit 一致；Reciprocal 真机是 vrec，
//   官方标称最大误差 1ulp（且默认 --cce-ftz=true 会把 Subnormal 结果清 0），
//   这里用 1/x 精确除法 ⇒ 只在 subnormal/最后 1ulp 上可能与真机不同。
static inline float  HsSqrtF(float x)  { return std::sqrt(x); }
static inline double HsSqrtF(double x) { return std::sqrt(x); }
template <typename T> static inline T HsSqrtF(T x) { return (T)std::sqrt((double)x); }

static inline float  HsAbsF(float x)  { return std::fabs(x); }
static inline double HsAbsF(double x) { return std::fabs(x); }
template <typename T> static inline T HsAbsF(T x) { return (x < T(0)) ? (T)(-x) : x; }

template <typename T> static inline T HsRecipF(T x) { return (T)1 / x; }

template <typename T>
static inline void Sqrt(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count) {
    HsUbRange(src, 0, (int64_t)count, "Sqrt");
    HsUbRange(dst, 0, (int64_t)count, "Sqrt");
    T* d = HsRaw(dst);
    const T* s = HsRaw(src);
    for (int32_t i = 0; i < count; ++i) d[i] = HsSqrtF(s[i]);
    HsVec(count);
}
template <typename T>
static inline void Abs(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count) {
    HsUbRange(src, 0, (int64_t)count, "Abs");
    HsUbRange(dst, 0, (int64_t)count, "Abs");
    T* d = HsRaw(dst);
    const T* s = HsRaw(src);
    for (int32_t i = 0; i < count; ++i) d[i] = HsAbsF(s[i]);
    HsVec(count);
}
template <typename T>
static inline void Reciprocal(const LocalTensor<T>& dst, const LocalTensor<T>& src, const int32_t& count) {
    HsUbRange(src, 0, (int64_t)count, "Reciprocal");
    HsUbRange(dst, 0, (int64_t)count, "Reciprocal");
    T* d = HsRaw(dst);
    const T* s = HsRaw(src);
    for (int32_t i = 0; i < count; ++i) d[i] = HsRecipF(s[i]);
    HsVec(count);
}
template <typename T>
static inline void Max(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                       const LocalTensor<T>& src1, const int32_t& count) {
    HsUbRange(src0, 0, (int64_t)count, "Max");
    HsUbRange(src1, 0, (int64_t)count, "Max");
    HsUbRange(dst, 0, (int64_t)count, "Max");
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    for (int32_t i = 0; i < count; ++i) d[i] = (a[i] > b[i]) ? a[i] : b[i];
    HsVec(count);
}
template <typename T>
static inline void Min(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                       const LocalTensor<T>& src1, const int32_t& count) {
    HsUbRange(src0, 0, (int64_t)count, "Min");
    HsUbRange(src1, 0, (int64_t)count, "Min");
    HsUbRange(dst, 0, (int64_t)count, "Min");
    T* d = HsRaw(dst);
    const T* a = HsRaw(src0);
    const T* b = HsRaw(src1);
    for (int32_t i = 0; i < count; ++i) d[i] = (a[i] < b[i]) ? a[i] : b[i];
    HsVec(count);
}
// 标量类型 S 单独推导：真机原型是 Maxs(const U&, const S&, const V&, const int32_t&)，
// 允许 Maxs(x, x, 0, n) 这类整型字面量（否则 T 会冲突成 float/int 而编译失败）。
template <typename T, typename S>
static inline void Maxs(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const S& scalar, const int32_t& count) {
    HsUbRange(src, 0, (int64_t)count, "Maxs");
    HsUbRange(dst, 0, (int64_t)count, "Maxs");
    const T sv = (T)scalar;
    T* d = HsRaw(dst);
    const T* s = HsRaw(src);
    for (int32_t i = 0; i < count; ++i) d[i] = (s[i] > sv) ? s[i] : sv;
    HsVec(count);
}
template <typename T, typename S>
static inline void Mins(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                        const S& scalar, const int32_t& count) {
    HsUbRange(src, 0, (int64_t)count, "Mins");
    HsUbRange(dst, 0, (int64_t)count, "Mins");
    const T sv = (T)scalar;
    T* d = HsRaw(dst);
    const T* s = HsRaw(src);
    for (int32_t i = 0; i < count; ++i) d[i] = (s[i] < sv) ? s[i] : sv;
    HsVec(count);
}

// ---------------------------------------------------------------- 搬运
template <typename T>
static inline void CopyRaw(T* dst, const T* src, uint32_t bytes) {
    std::memcpy((void*)dst, (const void*)src, (size_t)bytes);
}

// [w374] UB 越界检查：真机越界是静默踩内存 / 507035，本地必须报出来。
//   dstStride 按 32B datablock 计（与 AscendC 语义一致）。
template <typename T>
static inline void HsCheckUbWrite(const LocalTensor<T>& d, const DataCopyExtParams& cp,
                                  const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    for (uint32_t i = 0; i < cp.blockCount; ++i) {
        const int64_t need = (int64_t)i * ((int64_t)cp.blockLen + (int64_t)cp.dstStride * 32) +
                             (int64_t)cp.blockLen;
        const int64_t have = d.GetSize() * (int64_t)sizeof(T);
        if (need > have) {
            std::fprintf(stderr, "\n[HOSTSIM][UB-OOB] %s: dst needs %lld B, tensor has %lld B\n",
                         who, (long long)need, (long long)have);
            std::abort();
        }
    }
}
template <typename T>
static inline void HsCheckUbRead(const LocalTensor<T>& s, const DataCopyExtParams& cp,
                                 const char* who) {
    if (getenv("EIGH_NO_UB_CHECK") != nullptr) return;
    for (uint32_t i = 0; i < cp.blockCount; ++i) {
        const int64_t need = (int64_t)i * ((int64_t)cp.blockLen + (int64_t)cp.srcStride * 32) +
                             (int64_t)cp.blockLen;
        const int64_t have = s.GetSize() * (int64_t)sizeof(T);
        if (need > have) {
            std::fprintf(stderr, "\n[HOSTSIM][UB-OOB] %s: src needs %lld B, tensor has %lld B\n",
                         who, (long long)need, (long long)have);
            std::abort();
        }
    }
}

// GM -> UB
template <typename T>
static inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                               const DataCopyExtParams& cp, const DataCopyPadExtParams<T>&) {
    HsCheckUbWrite(dst, cp, "DataCopyPad GM->UB");
    // [w522] DataCopyPad 的真实语义就是「块长按字节、可以不是 32B 的倍数」（这就是它与
    //   DataCopy 的区别）；原来的对齐断言把能力砍掉了一半，导致列块/尾巴列（b=6 ⇒ 24B）
    //   没法建模。现在按字节 memcpy，长度任意。
    for (uint32_t i=0;i<cp.blockCount;++i)
        std::memcpy(reinterpret_cast<uint8_t*>(HsRaw(dst))+i*(cp.blockLen+cp.dstStride*32),
                    reinterpret_cast<const uint8_t*>(HsRaw(src))+i*(cp.blockLen+cp.srcStride),cp.blockLen);
}

// UB -> GM
template <typename T>
static inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src,
                               const DataCopyExtParams& cp) {
    HsCheckUbRead(src, cp, "DataCopyPad UB->GM");
    // [w522] DataCopyPad 的真实语义就是「块长按字节、可以不是 32B 的倍数」（这就是它与
    //   DataCopy 的区别）；原来的对齐断言把能力砍掉了一半，导致列块/尾巴列（b=6 ⇒ 24B）
    //   没法建模。现在按字节 memcpy，长度任意。
    for (uint32_t i=0;i<cp.blockCount;++i)
        std::memcpy(reinterpret_cast<uint8_t*>(HsRaw(dst))+i*(cp.blockLen+cp.dstStride),
                    reinterpret_cast<const uint8_t*>(HsRaw(src))+i*(cp.blockLen+cp.srcStride*32),cp.blockLen);
}

// GM -> UB（不带 pad 参数的重载，以防有调用点省略）
template <typename T>
static inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src,
                               const DataCopyExtParams& cp) {
    DataCopyPad(dst, src, cp, DataCopyPadExtParams<T>());
}

// ---------------------------------------------------------------- 基础搬运 DataCopy
// [w477] AscendC 标准原语 DataCopy（按元素计数，非 pad 版）。真机要求 GM/UB 起点与长度
//   32B 对齐（本仓库只按 8 的倍数长度调用）；主机侧按 memcpy 处理，并做 UB 越界检查。
template <typename T>
static inline void HsCheckDc(const LocalTensor<T>& t, uint32_t count, const char* who) {
    if ((int64_t)count > t.GetSize()) {
        std::fprintf(stderr, "\n[HOSTSIM][FATAL] %s: UB 越界 count=%u > size=%lld\n",
                     who, count, (long long)t.GetSize());
        std::fflush(stderr);
        std::abort();
    }
}
// GM -> UB
template <typename T>
static inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count) {
    HsCheckDc(dst, count, "DataCopy GM->UB dst");
    if ((int64_t)count > src.GetSize()) {
        std::fprintf(stderr, "\n[HOSTSIM][FATAL] DataCopy GM->UB src 越界 count=%u > size=%lld\n",
                     count, (long long)src.GetSize());
        std::fflush(stderr);
        std::abort();
    }
    std::memcpy(HsRaw(dst), HsRaw(src), (size_t)count * sizeof(T));
}
// UB -> GM
template <typename T>
static inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    HsCheckDc(src, count, "DataCopy UB->GM src");
    std::memcpy(HsRaw(dst), HsRaw(src), (size_t)count * sizeof(T));
}

// ============================================================================
// [w490] 重排族原语：Brcb / Transpose / TransDataTo5HD / Gather（+ Gatherb 未提供）
//
// 真机这些原语都存在，但仿真器此前一个都没有 ⇒ 依赖它们的向量化方案无法在本地验证。
// 语义来源（三路交叉，见 work/w490/REPORT.md 的逐字引用）：
//   ① CANN 9.0 官方 API 文档（hiascend canncommercial/900）
//   ② 本机归档的真机头文件摘录（CANNJudge-总库/.../work/recon/api_reference.md，
//      带 $A/x86_64-linux/asc/... 的文件名与行号）
//   ③ 仓库内**能编过真机**的官方参考算子代码（官方参考-cheevj 的 Transpose64）
//
// 通用纪律（与 w473 一致）：真机存在但本仿真器**没有**实现的形态（例如 Gather 的
// mask 形态、TransDataTo5HD 的 8bit 分支）一律**立刻 abort**，绝不静默算错。
// ============================================================================

// 逐字：impl/basic_api/utils/kernel_utils_constants.h:383
//   const int32_t NCHW_CONV_ADDR_LIST_SIZE = 16;
static const int32_t NCHW_CONV_ADDR_LIST_SIZE = 16;

[[noreturn]] static inline void HsFatal(const char* who, const char* what) {
    std::fprintf(stderr, "\n[HOSTSIM][FATAL] %s: %s\n", who, what);
    std::fflush(stderr);
    std::abort();
}

// ---------------------------------------------------------------- BrcbRepeatParams
// 逐字（真机头文件 include/basic_api/kernel_struct_brcb.h:37-53，2026-10-30 从 asc-devkit
// 取回的原文）：字段顺序/类型/默认值全部照抄，DEFAULT_* 取 impl/basic_api/utils/
// kernel_utils_constants.h:29-37 在 2201 下的值（BLK_NUM=8、BLK_STRIDE=1、REPEAT_STRIDE=8）。
// 官方调用示例用的是**大括号聚合初始化** `AscendC::Brcb(dst, src, 4, {1,8});`，
// 构造函数签名是 (uint16_t dstBlkStrideIn, uint16_t dstRepStrideIn)。
struct BrcbRepeatParams {
    __aicore__ BrcbRepeatParams() {}
    __aicore__ BrcbRepeatParams(const uint16_t dstBlkStrideIn, const uint16_t dstRepStrideIn)
        : dstBlkStride(dstBlkStrideIn), dstRepStride(dstRepStrideIn) {}
    uint32_t blockNumber = 8;         // DEFAULT_BLK_NUM（2201）
    uint16_t dstRepStride = 8;        // DEFAULT_REPEAT_STRIDE
    uint16_t dstBlkStride = 1;        // DEFAULT_BLK_STRIDE
    uint8_t src0BlkStride = 1;
    uint8_t src1BlkStride = 1;
    uint8_t src0RepStride = 8;
    uint8_t src1RepStride = 8;
    bool repeatStrideMode = false;
    bool strideSizeMode = false;
};

// ---------------------------------------------------------------- TransDataTo5HDParams
// 逐字（真机头文件 include/basic_api/kernel_struct_transpose.h:66-84）：
//   struct TransDataTo5HDParams {
//       constexpr __aicore__ TransDataTo5HDParams() = default;
//       constexpr __aicore__ TransDataTo5HDParams(
//           const bool dstHighHalfIn, const bool srcHighHalfIn, const uint8_t repeatTimesIn,
//           const uint16_t dstRepStrideIn, const uint16_t srcRepStrideIn)
//           : dstHighHalf(dstHighHalfIn), srcHighHalf(srcHighHalfIn), repeatTimes(repeatTimesIn),
//             dstRepStride(dstRepStrideIn), srcRepStride(srcRepStrideIn) {}
//       bool dstHighHalf = false;
//       bool srcHighHalf = false;
//       uint8_t repeatTimes = 1;
//       uint16_t dstRepStride = 0;
//       uint16_t srcRepStride = 0;
//   };
struct TransDataTo5HDParams {
    constexpr __aicore__ TransDataTo5HDParams() {}
    constexpr __aicore__ TransDataTo5HDParams(const bool dstHighHalfIn, const bool srcHighHalfIn,
                                              const uint8_t repeatTimesIn, const uint16_t dstRepStrideIn,
                                              const uint16_t srcRepStrideIn)
        : dstHighHalf(dstHighHalfIn), srcHighHalf(srcHighHalfIn), repeatTimes(repeatTimesIn),
          dstRepStride(dstRepStrideIn), srcRepStride(srcRepStrideIn) {}
    bool dstHighHalf = false;      // 仅 int8_t/uint8_t 有效（其他类型真机会 assert 必须是 false）
    bool srcHighHalf = false;      // 同上
    uint8_t repeatTimes = 1;       // 真机 CheckValueRange: [0, 255]
    uint16_t dstRepStride = 0;     // 单位 32B DataBlock
    uint16_t srcRepStride = 0;     // 单位 32B DataBlock
};

// ---------------------------------------------------------------- Brcb
// 逐字（include/basic_api/kernel_operator_vec_brcb_intf.h:43-44）：
//   template <typename T>
//   __aicore__ inline void Brcb(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
//                               const uint8_t repeatTime, const BrcbRepeatParams& repeatParams)
//
// 语义（官方真值伪代码，注意 **不是** 把元素复制 8 份，而是「一个元素填满一个 32B DataBlock」）：
//   for i in 0..repeatTime-1:              # 每次迭代吃 src 的 8 个元素
//     for j in 0..7:
//       srcEleIndex = i*8 + j
//       dstBlock    = i*dstRepStride + j*(dstBlkStride==0 ? 1 : dstBlkStride)   # 单位 DataBlock
//       dst[dstBlock 的整块(32B)] = src[srcEleIndex]                          # 整块同值
// ⇒ fp32：每次迭代写 8×8=64 个 float；half/b16：8×16=128 个元素。
// 限制：dstBlkStride=0 按 1 处理；src 不支持 stride（恒连续读）；dst/src 不可重叠。
template <typename T>
static inline void Brcb(const LocalTensor<T>& dst, const LocalTensor<T>& src0,
                        const uint8_t repeatTime, const BrcbRepeatParams& repeatParams) {
    const int32_t epb = HsElemsPerBlock<T>();          // 32B 里的元素数
    const int32_t blkStride = (repeatParams.dstBlkStride == 0) ? 1 : repeatParams.dstBlkStride;
    if (repeatTime == 0) return;                       // A2/A3：repeatTime=0 是 NOP
    if (HsRaw(src0) == HsRaw(dst)) {                   // 真机 assert：src0 与 dst 不可同址
        HsFatal("Brcb", "src0 与 dst 的物理地址相同（真机 assert：Brcb 不支持 src/dst 同址）");
    }
    HsUbRange(src0, 0, (int64_t)repeatTime * 8, "Brcb src");
    for (int32_t r = 0; r < (int32_t)repeatTime; ++r) {
        for (int32_t j = 0; j < 8; ++j) {
            const int64_t sIdx = (int64_t)r * 8 + j;
            const int64_t dBlk = (int64_t)r * repeatParams.dstRepStride + (int64_t)j * blkStride;
            const int64_t dBase = dBlk * epb;
            HsUbRange(dst, dBase, epb, "Brcb dst");
            T v;
            std::memcpy(&v, &HsRaw(src0)[sIdx], sizeof(T));   // 按位复制（NaN payload / -0 不失真）
            for (int32_t k = 0; k < epb; ++k) std::memcpy(&HsRaw(dst)[dBase + k], &v, sizeof(T));
        }
        HsVec(8 * epb);                                  // 每次迭代 = 1 条指令（256B 写）
    }
}

// ---------------------------------------------------------------- Gather
// 前置声明：count 版（下面第一个重载）复用 mask 版的实现体，与真机 intf_impl 的做法一致。
template <typename T>
static inline void HsGatherMasked(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                  const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseOffset,
                                  const uint64_t maskLo, const uint64_t maskHi, const uint8_t repeatTime,
                                  const uint16_t dstRepStride, const char* who);

// 逐字（include/basic_api/kernel_operator_vec_gather_intf.h:97-100，Level 2）：
//   template <typename T>
//   __aicore__ inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
//       const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr, const uint32_t count)
// 官方取值：dst[i] = src[(srcBaseAddr + srcOffset[i]) / sizeof(T)]
// ★ srcOffset 的单位是**字节**（官方示例：half 张量 128 个元素、srcOffset 首元素 254，
//   输出首元素 127 = 254/2 ⇒ 字节，不是元素）。srcBaseAddr 同为字节。
template <typename T>
static inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                          const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr,
                          const uint32_t count) {
    // 与真机 intf_impl 的 count 版逐行同构：先跑 count/eper 个满 repeat，再跑一次尾部
    // （真机去掉了 dstRepStride=DEFAULT_REPEAT_STRIDE=8 这一段，即 8 个 DataBlock = 1 个 repeat）。
    const int32_t eper = HsElemsPerRepeat<T>();
    if (srcBaseAddr % (uint32_t)sizeof(T) != 0u) {
        std::fprintf(stderr,
                     "\n[HOSTSIM][FATAL] Gather: srcBaseAddr=%u 不是 sizeof(T)=%llu 的整数倍"
                     "（真机 assert：srcBaseAddr must be divisible by sizeof(T)）\n",
                     srcBaseAddr, (unsigned long long)sizeof(T));
        std::fflush(stderr);
        std::abort();
    }
    const int32_t reps = (int32_t)(count / (uint32_t)eper);
    const int32_t tail = (int32_t)(count % (uint32_t)eper);
    if (reps > 0) {
        HsGatherMasked<T>(dst, src, srcOffset, srcBaseAddr, ~0ull, ~0ull, (uint8_t)reps,
                          (uint16_t)(8), "Gather/full");
    }
    if (tail > 0) {
        const uint64_t lo = (tail >= 64) ? ~0ull : ((1ull << tail) - 1ull);
        const uint64_t hi = (tail <= 64) ? 0ull : ((tail >= 128) ? ~0ull : ((1ull << (tail - 64)) - 1ull));
        HsGatherMasked<T>(dst[count - (uint32_t)tail], src, srcOffset[count - (uint32_t)tail],
                          srcBaseAddr, lo, hi, 1, 8, "Gather/tail");
    }
}

// 高维切分（mask）形态。真机实现体（dav_c220/kernel_operator_vec_gather_impl.h:57-104）
// 只是把 mask 交给 SetMask 后发 vgather；Level 2 的 count 版在
// kernel_operator_vec_gather_intf_impl.h:182-245 里就是
//   「repeatTime = count/eper 的全量循环」 + 「一次 mask=剩余个数的尾部调用」
// ⇒ 由此反推 Level 0 语义：repeat r 内 lane j 命中 mask 时
//   dst[r*dstRepStride*epb + j] = src[(srcBaseOffset + srcOffset[r*eper + j]) / sizeof(T)]
//   （dst 位置 = lane 位置，**不压缩**）。
// ★ 但「命中的 lane 是否被压缩到 dst 低位」官方没有真值伪代码，所以本仿真器只接受
//   **前缀掩码**（低位连续 1）：前缀掩码下两种解释完全同构，实现可证明正确；
//   非前缀掩码一律 abort，不给可能和真机不一致的结果。
template <typename T>
static inline void HsGatherMasked(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                  const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseOffset,
                                  const uint64_t maskLo, const uint64_t maskHi, const uint8_t repeatTime,
                                  const uint16_t dstRepStride, const char* who) {
    const int32_t epb = HsElemsPerBlock<T>();
    const int32_t epr = HsElemsPerRepeat<T>();
    // 前缀掩码校验（只看本 dtype 一个 repeat 的有效 lane 数 epr：fp32=64、16bit=128）：
    // 低位连续 1，其后必须全 0，否则返回 -1
    auto prefixLen = [epr](uint64_t lo, uint64_t hi) -> int32_t {
        int32_t k = 0;
        bool zeroSeen = false;
        for (int32_t b = 0; b < epr; ++b) {
            const bool bit = (b < 64) ? (((lo >> b) & 1ull) != 0ull) : (((hi >> (b - 64)) & 1ull) != 0ull);
            if (!zeroSeen) {
                if (bit) ++k; else zeroSeen = true;
            } else if (bit) {
                return -1;
            }
        }
        return k;
    };
    const int32_t nLane = prefixLen(maskLo, maskHi);
    if (nLane < 0 || nLane > epr) {
        std::fprintf(stderr,
                     "\n[HOSTSIM][FATAL] %s: hostsim 只支持**前缀掩码**（低位连续的 1），"
                     "当前 mask=0x%llx/0x%llx。\n  「命中 lane 是否压缩到 dst 低位」官方无真值定义，"
                     "本仿真器拒绝猜测（真机结果未必与本地一致）。\n",
                     who, (unsigned long long)maskLo, (unsigned long long)maskHi);
        std::fflush(stderr);
        std::abort();
    }
    // 实际摸到的上界：dst = (repeatTime-1)*dstRepStride*epb + nLane；
    // 偏移表只读 (repeatTime-1)*eper + nLane 项
    if (nLane > 0) {
        HsUbRange(srcOffset, 0, (int64_t)(repeatTime - 1) * (int64_t)epr + nLane, who);
        HsUbRange(dst, 0, (int64_t)(repeatTime - 1) * (int64_t)dstRepStride * epb + nLane, who);
    }
    const int64_t srcBytes = src.GetSize() * (int64_t)sizeof(T);
    for (int32_t r = 0; r < (int32_t)repeatTime; ++r) {
        for (int32_t j = 0; j < nLane; ++j) {
            const int64_t idxBase = (int64_t)r * epr + j;
            const uint64_t byteOff = (uint64_t)srcBaseOffset + (uint64_t)HsRaw(srcOffset)[idxBase];
            const int64_t sIdx = (int64_t)(byteOff / (uint64_t)sizeof(T));
            if (getenv("EIGH_NO_UB_CHECK") == nullptr &&
                (sIdx < 0 || (sIdx + 1) * (int64_t)sizeof(T) > srcBytes)) {
                std::fprintf(stderr, "\n[HOSTSIM][UB-OOB] %s: 偏移 %llu B → src[%lld]，src 只有 %lld 个元素\n",
                             who, (unsigned long long)byteOff, (long long)sIdx, (long long)src.GetSize());
                std::fflush(stderr);
                std::abort();
            }
            const int64_t dIdx = (int64_t)r * (int64_t)dstRepStride * epb + j;
            HsUbRange(dst, dIdx, 1, who);
            std::memcpy(&HsRaw(dst)[dIdx], &HsRaw(src)[sIdx], sizeof(T));
        }
        HsVec(epr);                                   // 每个 repeat 一条 vgather
    }
}

template <typename T>
static inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                          const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr,
                          const uint64_t mask, const uint8_t repeatTime, const uint16_t dstRepStride) {
    HsGatherMasked<T>(dst, src, srcOffset, srcBaseAddr, mask, 0ull, repeatTime, dstRepStride,
                      "Gather(mask)");
}

template <typename T>
static inline void Gather(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                          const LocalTensor<uint32_t>& srcOffset, const uint32_t srcBaseAddr,
                          const uint64_t mask[], const uint8_t repeatTime, const uint16_t dstRepStride) {
    HsGatherMasked<T>(dst, src, srcOffset, srcBaseAddr, mask[0], mask[1], repeatTime, dstRepStride,
                      "Gather(mask[2])");
}

// ---------------------------------------------------------------- Transpose（16×16 普通转置）
// 逐字（include/basic_api/kernel_operator_vec_transpose_intf.h:49-50）：
//   template <typename T>
//   __aicore__ inline void Transpose(const LocalTensor<T>& dst, const LocalTensor<T>& src);
// ★★ 数据类型：Atlas A2（910B）上「普通转置」**只支持 uint16_t / int16_t / half**。
//   ① 接口层 assert：impl/basic_api/kernel_operator_vec_transpose_intf_impl.h:113
//      ASCENDC_ASSERT((SupportType<PrimT<T>, int16_t, uint16_t, half>()), ...)
//   ② 实现层把指针直接强转 16bit：dav_c220/kernel_operator_vec_transpose_impl.h:296-308
//      vtranspose((__ubuf__ uint16_t*)dst, (__ubuf__ uint16_t*)src)
//   ⇒ Transpose<float> 能编过，但真机上要么断言失败、要么静默输出垃圾。**fp32 禁用**。
// 语义：src 是 16×16 行主序（每行 16 元素 = 32B = 1 个 DataBlock，共 16 块），dst = srcᵀ。
template <typename T>
static inline void Transpose(const LocalTensor<T>& dst, const LocalTensor<T>& src) {
    if (sizeof(T) != 2) {
        std::fprintf(stderr,
                     "\n[HOSTSIM][FATAL] Transpose: 元素宽度 %llu B 不被支持。\n"
                     "  真机 vtranspose 是 16bit 专用指令，Atlas A2 上只接受 uint16_t/int16_t/half；\n"
                     "  fp32 必须改用 TransDataTo5HD（见 work/w490/PRIMER.md 第 1 节）。\n",
                     (unsigned long long)sizeof(T));
        std::fflush(stderr);
        std::abort();
    }
    const int64_t need = 16 * 16;
    if (src.GetSize() < need || dst.GetSize() < need) {
        HsFatal("Transpose", "16×16 转置至少需要 256 个元素");
    }
    HsUbRange(src, 0, need, "Transpose src");
    HsUbRange(dst, 0, need, "Transpose dst");
    for (int32_t i = 0; i < 16; ++i)
        for (int32_t j = 0; j < 16; ++j)
            std::memcpy(&HsRaw(dst)[j * 16 + i], &HsRaw(src)[i * 16 + j], sizeof(T));
    HsVec(need);
}

// ---------------------------------------------------------------- TransDataTo5HD
// 逐字（include/basic_api/kernel_operator_vec_transpose_intf.h:60-62 / 64-66 / 72-74）：
//   // NCHW_CONV_ADDR_LIST_SIZE 值为 16
//   template <typename T>
//   __aicore__ inline void TransDataTo5HD(const LocalTensor<T> (&dstList)[NCHW_CONV_ADDR_LIST_SIZE],
//       const LocalTensor<T> (&srcList)[NCHW_CONV_ADDR_LIST_SIZE], const TransDataTo5HDParams& nchwconvParams)
//   template<typename T>
//   __aicore__ inline void TransDataTo5HD(uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE],
//       uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE], const TransDataTo5HDParams& nchwconvParams)
//   template <typename T>
//   __aicore__ inline void TransDataTo5HD(const LocalTensor<uint64_t>& dst,
//       const LocalTensor<uint64_t>& src, const TransDataTo5HDParams& nchwconvParams)
//
// 单次 repeat 的转换规则（官方原文 + 官方 int32 示例）：
//   * 32 位元素（=fp32）：src 的 16 个 DataBlock 各 8 个数，指令内部循环 8 次，
//     第 k 次取 16 个 block 的第 k 个数 → 组成**2 个**新 DataBlock 写入目的地址；
//     结果 = 16×8 矩阵的转置 = 8 行 × 16 列。
//     ⇒ dstList[2k]   ← dst 第 k 行前 8 个（src 行 0..7 的第 k 列）
//        dstList[2k+1] ← dst 第 k 行后 8 个（src 行 8..15 的第 k 列）
//   * 16 位元素：16 个 block 各 16 个数，循环 16 次 → 每次组成 1 个完整 DataBlock，
//     ⇒ dstList[k] ← src 行 0..15 的第 k 列（16 个数）
//   * repeatTimes：src 地址按 srcRepStride 个 DataBlock、dst 按 dstRepStride 个 DataBlock 递增。
// 交叉验证：官方参考 cheevj_her2k 的 Transpose64 正是
//   srcList[i] = &src[(rowGroup*16+i)*tile]; dstList[2k] = &dst[rowGroup*16 + k*tile];
//   dstList[2k+1] = 同上 +8; params(false,false,tile/8,tile,1) —— 与本实现逐元素一致。
template <typename T>
static inline void HsTransDataTo5HDImpl(uint64_t (&dstList)[NCHW_CONV_ADDR_LIST_SIZE],
                                        uint64_t (&srcList)[NCHW_CONV_ADDR_LIST_SIZE],
                                        const TransDataTo5HDParams& p, const char* who) {
    const int32_t epb = HsElemsPerBlock<T>();          // 32B / sizeof(T)
    if (sizeof(T) != 1 && sizeof(T) != 2 && sizeof(T) != 4) {
        HsFatal(who, "hostsim 只实现 1/2/4 字节类型（真机支持 int8/uint8/int16/uint16/half/"
                     "int32/uint32/float）");
    }
    if (sizeof(T) != 1 && (p.dstHighHalf || p.srcHighHalf)) {
        HsFatal(who, "dstHighHalf/srcHighHalf 只对 int8_t/uint8_t 有效（真机 assert 必须为 false）");
    }
    if (sizeof(T) == 1) {
        HsFatal(who, "hostsim 未实现 8bit 分支（srcHighHalf/dstHighHalf 半块语义未核对）。"
                     "请用 half/fp32 走这条接口。");
    }
    const int32_t nRep = (int32_t)p.repeatTimes;
    if (nRep <= 0) return;
    const uint64_t srcStep = (uint64_t)p.srcRepStride * 32u;   // 单位：字节
    const uint64_t dstStep = (uint64_t)p.dstRepStride * 32u;
    for (int32_t r = 0; r < nRep; ++r) {
        T* s[16];
        T* d[16];
        for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
            s[i] = HsAddrAs<T>(srcList[i] + (uint64_t)r * srcStep, 32, who);
            d[i] = HsAddrAs<T>(dstList[i] + (uint64_t)r * dstStep, 32, who);
        }
        // [w490b] 真机实证（w490-t1 在 n=50 上 RE）：**同一条指令内 16 个目的地址必须互不相同**。
        //   t1 曾把「最右那组的 16 列装不下时越界的那半块」全部指到同一个废块，于是同一条
        //   指令里有 8 个 dst 地址完全相同 —— 本地原来只查对齐/区间，这种非法形状看不出来，
        //   真机直接 RE。这里补上检查：dst 两两不同。
        //   注意：**源**地址允许重复（把不存在的行指回第 0 行是合法的广播读，n=15 在真机上
        //   已经验证过），所以 srcList 不做这项检查。
        for (int32_t a = 0; a < NCHW_CONV_ADDR_LIST_SIZE; ++a) {
            for (int32_t b = a + 1; b < NCHW_CONV_ADDR_LIST_SIZE; ++b) {
                if (d[a] == d[b]) {
                    char msg[512];
                    std::snprintf(msg, sizeof(msg),
                        "同一条指令内 dstList[%d] 与 dstList[%d] 指向同一个 32B 块（%p, repeat=%d/%d）。"
                        "真机对这种目的地址冲突直接 RE（w490-t1 n=50 实测）；"
                        "请让 dst 的行 stride ≥ 16 列组宽度（例如 R=16*ceil(n/16)）以消除尾块。",
                        (int)a, (int)b, (void*)d[a], (int)r, (int)nRep);
                    HsFatal(who, msg);
                }
            }
        }
        HsVec(16 * epb);                              // 一次 repeat 搬 512B
        if (sizeof(T) == 2) {
            for (int32_t k = 0; k < 16; ++k)
                for (int32_t i = 0; i < 16; ++i)
                    std::memcpy(&d[k][i], &s[i][k], sizeof(T));
        } else {
            for (int32_t k = 0; k < epb; ++k)
                for (int32_t i = 0; i < 16; ++i)
                    std::memcpy(&d[2 * k + (i >> 3)][i & 7], &s[i][k], sizeof(T));
        }
    }
}

template <typename T>
static inline void TransDataTo5HD(uint64_t (&dstList)[NCHW_CONV_ADDR_LIST_SIZE],
                                  uint64_t (&srcList)[NCHW_CONV_ADDR_LIST_SIZE],
                                  const TransDataTo5HDParams& nchwconvParams) {
    HsTransDataTo5HDImpl<T>(dstList, srcList, nchwconvParams, "TransDataTo5HD");
}

template <typename T>
static inline void TransDataTo5HD(const LocalTensor<uint64_t>& dst, const LocalTensor<uint64_t>& src,
                                  const TransDataTo5HDParams& nchwconvParams) {
    HsUbRange(dst, 0, NCHW_CONV_ADDR_LIST_SIZE, "TransDataTo5HD dstList");
    HsUbRange(src, 0, NCHW_CONV_ADDR_LIST_SIZE, "TransDataTo5HD srcList");
    uint64_t dstList[NCHW_CONV_ADDR_LIST_SIZE];
    uint64_t srcList[NCHW_CONV_ADDR_LIST_SIZE];
    for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
        dstList[i] = HsRaw(dst)[i];
        srcList[i] = HsRaw(src)[i];
    }
    HsTransDataTo5HDImpl<T>(dstList, srcList, nchwconvParams, "TransDataTo5HD");
}

template <typename T>
static inline void TransDataTo5HD(const LocalTensor<T> (&dstList)[NCHW_CONV_ADDR_LIST_SIZE],
                                  const LocalTensor<T> (&srcList)[NCHW_CONV_ADDR_LIST_SIZE],
                                  const TransDataTo5HDParams& nchwconvParams) {
    uint64_t d[NCHW_CONV_ADDR_LIST_SIZE];
    uint64_t s[NCHW_CONV_ADDR_LIST_SIZE];
    for (int32_t i = 0; i < NCHW_CONV_ADDR_LIST_SIZE; ++i) {
        d[i] = (uint64_t)dstList[i].GetPhyAddr();
        s[i] = (uint64_t)srcList[i].GetPhyAddr();
    }
    HsTransDataTo5HDImpl<T>(d, s, nchwconvParams, "TransDataTo5HD");
}

// ---------------------------------------------------------------- 杂项
static inline int64_t GetBlockIdx() { return McBlockIdx(); }
static inline int64_t GetBlockNum() { return McBlockNum(); }
static inline int64_t GetSubBlockNum() { return 1; }
// [w480-mixmap] hostsim 模拟的是 AIV_ONLY 网格（blockIdx 直接就是 0..numBlocks-1，没有 subblock 划分），
//   所以 GetSubBlockIdx 恒 0。kernel 侧用 ASCENDC_HOSTSIM 走恒等映射，避免把公式带进本地对拍。
static inline int64_t GetSubBlockIdx() { return 0; }

// [w51-par] 跨核屏障：单核（blocks==1）时是空操作；多核模拟时是真屏障。
//   计数按线程统计，用于核对「所有核执行的屏障次数一致」这一死锁前提。
inline int64_t& SyncAllCount() { return HsCtx().syncAll; }
// [W505] 零参形式也加模板参数：社区任务生产档里写的是 SyncAll<false>()（GM 软屏障）。
//   注：这只是在替身里让它编得过；真机到底有没有这一形式，由 w505 canary 提交验证。
template <bool ISAIVONLY = true>
inline void SyncAll() {
    SyncAllCount() += 1;
    if (McBarrierPtr() != nullptr) McBarrierPtr()->wait();
}

// [W505] DCache 刷新替身：本替身没有 DCache，纯空操作（只记计数供审计）。
inline int64_t& DcciCount() { return HsCtx().dcci; }
enum class CacheLine : int32_t { ENTIRE_DATA_CACHE = 0, SINGLE_CACHE_LINE = 1 };
enum class DcciDst : int32_t { CACHELINE_OUT = 0, CACHELINE_UB = 1 };
template <typename T, CacheLine LINE = CacheLine::ENTIRE_DATA_CACHE,
          DcciDst DST = DcciDst::CACHELINE_OUT>
static inline void DataCacheCleanAndInvalid(const GlobalTensor<T>& gm) {
    (void)gm;
    DcciCount() += 1;
}

// [W491] 官方多核写法（官方参考 cheevj / cgetrf 里用的就是这两组）：
//     AscendC::SyncAll<true>(barrierGlobal, barrierLocal, participants);
//     CrossCoreSetFlag<0x2, PIPE_MTE3>(flagId);  CrossCoreWaitFlag(flagId);
// 替身里的建模口径：
//   * SyncAll<..>(gm, ub, participants)：真屏障 + 两个方向的 GM 全序栅栏
//     （真机上这就是全核屏障，前后写读可见；替身 pthread 屏障不自动给栅栏，必须自己加）。
//     `participants` 必须是本 grid 的全部核。**不等于 blocks 时真机会挂到超时**，
//     所以这里直接 abort（不是挂住），让本地一跑就炸出来；EIGH_MC_STRICT=0 可降级为告警。
//   * CrossCoreSetFlag / CrossCoreWaitFlag：AIC<->AIV 的核间握手。替身只有一条流水线、
//     没有 MIX 拆分，无法真建模，只记计数供 flags.py 做配对审计（Set/Wait 数必须相等）。
inline int64_t& SyncAllBarrierCount() { return HsCtx().syncAllBarrier; }
inline int64_t& CrossCoreSetCount() { return HsCtx().crossSet; }
inline int64_t& CrossCoreWaitCount() { return HsCtx().crossWait; }

static inline void McCheckParticipants(int32_t participants) {
    if (participants <= 0) return;
    const int64_t blocks = McBlockNum();
    if (blocks <= 1) return;
    if ((int64_t)participants == blocks) return;
    const char* e = std::getenv("EIGH_MC_STRICT");
    const bool strict = (e == nullptr) || (std::strcmp(e, "0") != 0);
    if (strict) {
        std::fprintf(stderr,
                     "[HOSTSIM] SyncAll participants=%d != blocks=%lld (真机会挂到超时); "
                     "设 EIGH_MC_STRICT=0 可降级\n",
                     (int)participants, (long long)blocks);
        std::fflush(stderr);
        std::abort();
    }
    std::fprintf(stderr, "[HOSTSIM] warn: SyncAll participants=%d != blocks=%lld\n",
                 (int)participants, (long long)blocks);
}

// 官方签名的三种形态都收：Tensor 形态是主用法，裸指针形态给手写 kernel 用。
template <bool ISAIVONLY = true>
static inline void SyncAll(const GlobalTensor<int32_t>& gmBarrier,
                           const LocalTensor<int32_t>& ubBarrier,
                           int32_t participants) {
    (void)gmBarrier; (void)ubBarrier;
    SyncAllBarrierCount() += 1;
    McCheckParticipants(participants);
    __sync_synchronize();
    if (McBarrierPtr() != nullptr) McBarrierPtr()->wait();
    __sync_synchronize();
}

template <bool ISAIVONLY = true>
static inline void SyncAll(int32_t* gmBarrier, int32_t* ubBarrier, int32_t participants) {
    (void)gmBarrier; (void)ubBarrier;
    SyncAllBarrierCount() += 1;
    McCheckParticipants(participants);
    __sync_synchronize();
    if (McBarrierPtr() != nullptr) McBarrierPtr()->wait();
    __sync_synchronize();
}

template <bool ISAIVONLY = true>
static inline void SyncAll(uint64_t* gmBarrier, uint64_t* ubBarrier, int32_t participants) {
    (void)gmBarrier; (void)ubBarrier;
    SyncAllBarrierCount() += 1;
    McCheckParticipants(participants);
    __sync_synchronize();
    if (McBarrierPtr() != nullptr) McBarrierPtr()->wait();
    __sync_synchronize();
}

template <uint8_t MODE = 0x2, pipe_t PIPE = PIPE_MTE3>
static inline void CrossCoreSetFlag(int32_t flagId) {
    (void)flagId;
    CrossCoreSetCount() += 1;
}

static inline void CrossCoreWaitFlag(int32_t flagId) {
    (void)flagId;
    CrossCoreWaitCount() += 1;
}

static inline void PRINTF(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vfprintf(stderr, fmt, ap);
    va_end(ap);
}

// ---------------------------------------------------------------------------
// [w521] cube backend-0 stand-in: matmul::MatmulImpl over host GM buffers.
//
// The PC shim has no cube, so the M1 kernel's EighGemm would be untestable
// locally.  Call sequence copied from the verified device glue (w492/pkg2
// L7473-7507):
//     Init(&cubeTiling, &pipe); SetHF32(false, 0); SetSingleShape(m, n, k);
//     SetOrgShape(m, n, k, ldB); SetTensorA(A,false); SetTensorB(B,false);
//     IterateAll(C, false)  x calls;  End();
//
// Conventions (the kernel must obey these; both device and this model agree):
//   A : m x k, row stride = k        B : k x n, row stride = ldB
//   C : m x n, row stride = n  (C must be a COMPACT m x n block -- CUBE_AIV/w486)
// Accumulation is SEQUENTIAL f32 with f32 storage, i.e. deliberately
// pessimistic versus any blocked K order the real cube may use; HF32 is off.
// HsCubeCalls() lets the kernel's [A*] asserts check the expected GEMM count.
// ---------------------------------------------------------------------------
struct HsCubeStats {
    long long calls = 0;
    long long flops = 0;
};
// 断言出口：kernel 源码里不许出现 std::/printf（lint_device 文本扫描会判 ERROR），
//   所以 hostsim 侧提供这个函数，设备侧由 #if 分支换成 AscendC::PRINTF + 自旋。
[[noreturn]] inline void EighHostFail(int line, const char* cond) {
    std::printf("[eigh_big] ASSERT FAIL line %d: %s\n", line, cond);
    std::fflush(stdout);
    std::abort();
}

inline HsCubeStats& HsCubeStatsRef() {
    static HsCubeStats s;
    return s;
}
inline long long HsCubeCalls() { return HsCubeStatsRef().calls; }
inline long long HsCubeFlops() { return HsCubeStatsRef().flops; }
inline void HsCubeReset() { HsCubeStatsRef() = HsCubeStats{}; }

// [w522] 守卫：不用 cube 的变体会 #include lib/matmul/matmul_intf.h，
//   那里 `using ::matmul::MatmulImpl;` 会和本垫片撞重定义 ⇒ 默认开启，
//   仅由 run.py 对含 `lib/matmul` 的变体传 -DHOSTSIM_NO_CUBE_STANDIN 关掉。
#ifndef HOSTSIM_NO_CUBE_STANDIN
namespace matmul {

template <typename A, typename B, typename C>
class MatmulImpl {
public:
    template <typename TilingT>
    void Init(const TilingT* t, TPipe* pipe) {
        t_ = t;
        pipe_ = pipe;
    }
    void SetHF32(bool, int) {}
    void SetSingleShape(int64_t m, int64_t n, int64_t k) {
        m_ = m;
        n_ = n;
        k_ = k;
    }
    // [w522] 真机签名：SetOrgShape(orgM, orgN, orgK, orgKa, orgKb, orgKc)。
    //   orgKa/orgKb/orgKc = A/B/C 的行 stride（子矩阵视图），-1 ⇒ 紧凑（A: trA?m:k，
    //   B: trB?k:n，C: n）。旧版把第 4 个参数当 ldB 用，语义与真机不同（w521 的 Mul 曾经
    //   把 ldB 塞进 orgKa，真机上等于给 A 传了错的 stride）；现在两个名字都保留：
    //   只传 4 个参数时第 4 个仍是 ldB（历史调用点如 w492 胶水不受影响），传 5 个以上时
    //   按真机语义解释。
    // [w522] 两种调用都必须对，判断依据是真机语义而不是"历史上谁传了什么"：
    //   4 参 (orgM, orgN, A行stride, B行stride)            ← 真机 4 参 = orgKa/orgKb 取行 stride
    //   6 参 (orgM, orgN, orgK, orgKa, orgKb, orgKc)       ← 真机 5/6 参显式给三条 stride
    // 依据：本仓库真机 12/12 的 op_kernel/linalg_eigh.cpp:6928/7217 都是
    //   SetOrgShape(kDim, kDim, n, n) / SetOrgShape(kDim, kDim, kBigK, kDim)，
    //   注释原文就是"A / B 的行 stride = 输入矩阵的 n"。4 参时第 3 参是 **A 的行 stride**，
    //   紧凑 A（行 stride = K）也照样成立，所以历史 (M,N,K,ldB) 调用点不受影响。
    void SetOrgShape(int64_t orgM, int64_t orgN, int64_t a3, int64_t a4, int64_t a5 = -1,
                     int64_t a6 = -1) {
        (void)orgM;
        (void)orgN;
        if (a5 > 0 || a6 > 0) {          // 6 参：a3 = orgK（忽略），a4/a5/a6 = 三条 stride
            ldA_ = a4;
            ldB_ = a5;
            ldC_ = a6;
        } else {                          // 4 参：a3 = A 行 stride，a4 = B 行 stride，C 紧凑
            ldA_ = a3;
            ldB_ = a4;
            ldC_ = -1;
        }
    }
    void SetTensorA(const GlobalTensor<A>& a, bool tr) { a_ = a; trA_ = tr; }
    void SetTensorB(const GlobalTensor<B>& b, bool tr) { b_ = b; trB_ = tr; }
    void IterateAll(const GlobalTensor<C>& c, bool acc = false) {
        // [w521] 转置语义（与 eigh_big.h 的 EighGemm 契约一致，A 永远紧凑）：
        //   trA=false: A 存 M x K，元素(i,kk)=A[i*k + kk]     trA=true: A 存 K x M，=A[kk*m + i]
        //   trB=false: B 存 K x N，元素(kk,j)=B[kk*ldB + j]   trB=true: B 存 N x K，=B[j*ldB + kk]
        // [w522] acc=true 为开累加（C += A B）；acc=false 路径与 w521 逐字节相同。
        // [w522] A/C 也支持子矩阵 stride（orgKa/orgKc），与真机 SetOrgShape 一致。
        const int64_t kA = (ldA_ > 0) ? ldA_ : (trA_ ? m_ : k_);
        const int64_t kB = (ldB_ > 0) ? ldB_ : (trB_ ? k_ : n_);
        const int64_t kC = (ldC_ > 0) ? ldC_ : n_;
        for (int64_t i = 0; i < m_; ++i) {
            for (int64_t j = 0; j < n_; ++j) {
                float acc_ = 0.0f;
                for (int64_t kk = 0; kk < k_; ++kk) {
                    const float av = trA_ ? static_cast<float>(a_.p_[kk * kA + i])
                                           : static_cast<float>(a_.p_[i * kA + kk]);
                    const float bv = trB_ ? static_cast<float>(b_.p_[j * kB + kk])
                                          : static_cast<float>(b_.p_[kk * kB + j]);
                    acc_ += av * bv;
                }
                if (acc) {
                    c.p_[i * kC + j] = static_cast<C>(c.p_[i * kC + j] + acc_);
                } else {
                    c.p_[i * kC + j] = static_cast<C>(acc_);
                }
            }
        }
        HsCubeStatsRef().calls += 1;
        HsCubeStatsRef().flops += 2 * m_ * n_ * k_;
    }
    void End() {}

private:
    const void* t_ = nullptr;
    TPipe* pipe_ = nullptr;
    int64_t m_ = 0;
    int64_t n_ = 0;
    int64_t k_ = 0;
    int64_t ldA_ = -1;
    int64_t ldB_ = 0;
    int64_t ldC_ = -1;
    bool trA_ = false;
    bool trB_ = false;
    GlobalTensor<A> a_;
    GlobalTensor<B> b_;
};

}  // namespace matmul
#endif  // HOSTSIM_NO_CUBE_STANDIN

}  // namespace AscendC
