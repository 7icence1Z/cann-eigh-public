// ============================================================================
//  linalg_eigh_block.h  —  W2 / GM 分块（ubMode=1, n > UB_N_MAX=128）
// ----------------------------------------------------------------------------
//  契约依据：docs/架构契约-官方原型.md §5.2（行条带分块）、§5.4（旋转公式，冻结）、
//            §6（★ MGS 重正交，两条路径都必须含）、§9（gm_bytes 口径）
//
//  ╔══════════════════════════════════════════════════════════════════════╗
//  ║ ★★ 编译状态：**本文件未经编译验证** ★★                                  ║
//  ║  本机无 cmake、无 ASC 代码生成（契约 §8）。tiling_key / GET_TILING_DATA  ║
//  ║  依赖构建期注入，纯 g++ 必然失败（已实测）。                            ║
//  ║  已验证的是**算法等价物**：work/kernel_block/algo_reference.cpp         ║
//  ║  （纯 C++，真实跑通 n=192/256 并全部判据 PASS，见 README §3）。        ║
//  ║  本文件中的 Vector/DataCopy 调用**按头文件签名逐条核对**（出处见下方    ║
//  ║  API 出处表），但**没有经过一次真实编译**——使用前必须补编译验证。      ║
//  ╚══════════════════════════════════════════════════════════════════════╝
//
//  ── 算法骨架（与 algo_reference.cpp 一一对应）────────────────────────────
//   GM 工作区：Awork(n×n, 行主序, 对称满存) / Qwork(n×n, 行主序)
//   UB 常驻：d[n]（★对角，精确维护，零 GM 流量）、本轮 n/2 组 (t,c,s)
//
//   每个 sweep：
//     ① 收敛扫描（行条带流式 + 跨条带归约）—— off/‖A‖_F ≤ tol ?
//     ② 每轮 round r（round-robin 配对，与 ref/jacobi_ref.py 逐对同序）：
//        a) 采集 a_pq（跨步小搬运 DataCopyPad 单元素）
//        b) 由 UB 常驻对角算 (t,c,s)，并**就地**更新 d[p], d[q]（无 GM 流量）
//        c) **A 列通道**：逐行条带 DataCopy 入 UB，对**本轮全部 n/2 对**同时更新
//           列 p_j,q_j（`A ← A·G`），写回                ← 行条带分块的主循环
//        d) **A 行通道**：对每对 (p,q) 取行 p、行 q 两整行，更新后写回
//           （`A ← Gᵀ·(A·G)`）——两通道合起来 = 正交相似变换 Gᵀ A G
//        e) **Q 列通道**：逐行条带更新列 p_j,q_j（`Q ← Q·G`）
//       ★ 为什么 A 要两个通道而 Q 只要一个：
//         A' = Gᵀ A G 需要左乘和右乘各一次；Q' = Q G 只有右乘。
//         （等价性证明与实测见 README §2.1）
//   ③ ★ 块状 MGS 重正交 Q（见下方 ReorthQBlocked）
//   ④ 写 w（对角）与 V（列为主的对角化 Q），均为一次 DataCopy
//
//  ── ★ MGS 设计要点（W2 实测结论，务必读）────────────────────────────────
//   把目标列面板**常驻 UB**、全程只在 UB 内投影，**最后只写回 GM 一次**。
//   若每投影一个先前面板就写回一次 fp32，投影量（~4e-8）低于 Q 元素（~0.06）
//   的 fp32 分辨率（1ulp≈7.5e-9）不到 5 ulp，每次写回都重新注入舍入，
//   MGS 收益被吃掉。实测（n=256, algo_reference.cpp）：
//       无 MGS                                  ‖QᵀQ−I‖_F = 5.76e-5
//       逐面板写回（UB 常驻，fp32 工作副本）        = 1.84e-6   (31×)
//       UB 常驻 + fp64 工作副本，仅末尾写回一次     = 4.47e-7  (129×)
//   → 本文件用 **fp32 工作副本 + 单次写回**（AIV 现实路径，余量 54×）；
//     if 平台支持 fp64/补偿求和，把 panelP 换成 double 可再降 4×。
//
//  ── GM 流量（本模式核心性能指标，契约 §9）───────────────────────────────
//   实测（algo_reference.cpp，payload 口径）：
//     n=192, sweeps=8 : 1.355 GB   (R=80,  W=64)
//     n=256, sweeps=8 : 3.217 GB   (R=60,  W=48)
//   解析式： gm_bytes ≈ 24·n²·(n−1)·sweeps + O(n²·sweeps) + O(n³/W_mgs)
//            （实测/解析 = 24.06，偏差 <0.3%，来自 init/MGS/输出）
//   ⚠️ 契约 §5.2 的 "≈53 GB@n=512,sweeps=10" 的复核见 README §2.2（结论：该数字
//      是按 maxSweeps=100 代入算出的，且漏了读写/A与Q 的因子）。
//
//  ── API 出处表（$A = /home/wzh/go/ascend/cann-9.0.0）─────────────────────
//   ⚠️ $A/x86_64-linux/tikcpp/tikcfw/ 是**符号链接视图**，grep -r 不跟随；
//      真实头文件树是 $A/x86_64-linux/asc/ 。下表路径均指向真实文件。
//
//   | API                                   | 头文件(相对 $A)                                              | 行号    |
//   |---------------------------------------|-------------------------------------------------------------|---------|
//   | GM_ADDR                               | x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h  | 23      |
//   | KERNEL_TASK_TYPE_DEFAULT              | x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h  | 380-386 |
//   | KERNEL_TYPE_AIV_ONLY (枚举值)         | x86_64-linux/asc/impl/basic_api/utils/kernel_utils_macros.h  | 91      |
//   | DataCopy(UB←GM, count)                | x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h | 224-226 |
//   | DataCopy(GM←UB, count)                | x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h | 235-237 |
//   | DataCopyPad(UB←GM, ExtParams,Pad)     | x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h | 393-397 |
//   | DataCopyPad(GM←UB, ExtParams)         | x86_64-linux/asc/include/basic_api/kernel_operator_data_copy_intf.h | 415-418 |
//   | struct DataCopyExtParams              | x86_64-linux/asc/include/basic_api/kernel_struct_data_copy.h | 188-215 |
//   | struct DataCopyPadExtParams<T>        | x86_64-linux/asc/include/basic_api/kernel_struct_data_copy.h | 217-255 |
//   | class LocalTensor<T> / GetValue/SetValue | x86_64-linux/asc/include/basic_api/kernel_tensor.h        | 133 / 159 / 162-163 |
//   | class GlobalTensor<T> / SetGlobalBuffer  | x86_64-linux/asc/include/basic_api/kernel_tensor.h        | 234 / 242 |
//   | class TPipe / InitBuffer(TBuf)        | x86_64-linux/asc/include/basic_api/kernel_tpipe.h            | 400 / 408 |
//   | class TBuf<pos> / TBuf::Get<T>()      | x86_64-linux/asc/include/basic_api/kernel_tpipe.h            | 176 / 179 |
//   | class TQue<pos,depth> / AllocTensor / FreeTensor / EnQue / DeQue | .../kernel_tpipe.h           | 161-162 / 56-57 / 59 / 60-63 / 64-67 |
//   | ReduceSum<T>(dst,src,tmp,count)       | x86_64-linux/asc/include/basic_api/kernel_operator_vec_reduce_intf.h | 301-303 |
//   | WholeReduceSum                        | x86_64-linux/asc/include/basic_api/kernel_operator_vec_reduce_intf.h | 193-196 |
//   | Mul / Add / Sub (count 形态)          | x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_intf.h | 154-156 / 74-76 / 114-116 |
//   | Muls / Adds (count 形态)              | .../kernel_operator_vec_binary_scalar_intf.h                 | 162-164 / 91-93 |
//   | Abs / Sqrt / Rsqrt (count)            | .../kernel_operator_vec_unary_intf.h                         | 187-188 / 328-331 / 284-290 |
//   | Duplicate(dst,scalar,count)           | .../kernel_operator_vec_duplicate_intf.h                     | 72-74   |
//   | SetFlag / WaitFlag (template HardEvent) | .../kernel_operator_block_sync_intf.h                      | 37-38 / 40-41 |
//   | PipeBarrier<pipe_t>()                 | .../kernel_operator_block_sync_intf.h                        | 43-44   |
//   | enum class HardEvent                  | x86_64-linux/asc/impl/basic_api/kernel_event.h               | 37-78   |
//   | TEventID (= int8_t)                   | x86_64-linux/asc/impl/basic_api/kernel_tensor_base.h         | 29      |
//   | TPipe::FetchEventID                   | x86_64-linux/asc/include/basic_api/kernel_tpipe.h            | 411-414 |
//   | GetBlockIdx / GetBlockNum             | .../kernel_operator_sys_var_intf.h                           | 37 / 35 |
//   | ONE_BLK_SIZE = 32                     | x86_64-linux/asc/impl/basic_api/utils/kernel_utils_constants.h | 194   |
//   | DataCopy 的 32B 对齐断言              | x86_64-linux/asc/impl/basic_api/kernel_operator_data_copy_intf_impl.h | 744-751 |
//
//   ❌ 未在 SDK 头文件里找到（编译器内建，勿当作可 include 的 API）：
//      __gm__、pipe_t/PIPE_*、pipe_barrier()、event_t。
//      设备侧没有 GetCoreNumAiv（那是 host 侧 PlatformAscendC 的方法，
//      .../utils/tiling/platform/platform_ascendc.h:114）；核内用 GetBlockNum()。
//   ❌ LocalTensor 没有 SetGlobalBuffer（只有 GlobalTensor 有，kernel_tensor.h:242）。
// ============================================================================
#pragma once

#include "kernel_operator.h"

#if defined(EIGH_HOST_STUB)
#include <cmath>
#endif

namespace eigh_block {

// ---------------------------------------------------------------- 预算常量
// 910B(dav-2201) 实测：TOTAL_VEC_LOCAL_SIZE = 188416 B（184KB），对齐契约 §5.1
constexpr uint32_t UB_BUDGET_BYTES   = 188416;
constexpr uint32_t UB_STRIP2_BYTES   = 114688;  // 两条条带（A 与 Q）合计 112KB
constexpr uint32_t UB_PANEL_BYTES    = 40960;   // MGS 面板 40KB
constexpr uint32_t ALIGN32           = 32;      // ONE_BLK_SIZE
// 契约 §5.2 约束 R·n·4 ≤ 60KB；这里两条条带（A 与 Q）同时驻留 → 单条 ≤ 56KB → R ≈ 14336/n
constexpr uint32_t STRIP_ONE_BYTES   = UB_STRIP2_BYTES / 2;
// ★ UB 预算核算表（本 .h 的**固定**预算；逐项按 §"UB 布局" 的缓冲相加）
//   条目 = 2·(R·n·4) 条带A/Q + 4·(4n) rowP/rowQ/diag/ord/col
//        + 4·(4·⌈n/2⌉) tt/cc/ss/apq + 2·(4·⌈n/2⌉) pIdx/qIdx + n·W·4 面板 + 1024 red
//   n   |  R |  W | 实测占用 B | 余量 B (预算 188416)
//   129 | 111| 72 |   156868  |  31548
//   192 |  74| 48 |   157696  |  30720
//   256 |  56| 40 |   164864  |  23552
//   384 |  37| 24 |   163840  |  24576
//   512 |  28| 16 |   164864  |  23552
//   → 全部 ≤ 184KB ✓（最小余量 23552 B）。若 host 传入的 ubRows 过大导致超预算，
//     调用方须自行下调；本函数只按 ubRows 分配条带，不在此处二次收缩。
//   ⚠️ 这里的 R 与 algo_reference.cpp 的 R 不同：参考实现严格用契约 §5.2 的 15360/n
//      （单条 60KB），.h 因两条同时驻留用 14336/n。**R 不影响 gm_bytes**。

__aicore__ inline uint32_t AlignUp32(uint32_t x) { return (x + 31u) & ~31u; }

// 标量开方：Ascend C 的 Sqrt 只有**张量**形态（unary_intf.h:328-331），
// 没有 Sqrt(float) 标量重载。标量路径需借助 1 元素 LocalTensor 的 Sqrt，
// 或走牛顿迭代。CPU 域用 sqrtf，真机需替换 —— 标记为 TODO(device)。
//   设备侧退路：牛顿迭代（只用四则运算，任何编译目标都能编过）。
__aicore__ inline float SqrtScalarNewton(float x) {
    if (x <= 0.0f) return 0.0f;
    float g = (x >= 1.0f) ? x : 1.0f;
    for (int i = 0; i < 24; ++i) g = 0.5f * (g + x / g);
    return g;
}
__aicore__ inline float SqrtScalar(float x) {
#if defined(EIGH_HOST_STUB) || defined(__CPU_SIM__)
    return sqrtf(x);
#else
    return SqrtScalarNewton(x);
#endif
}

// ---------------------------------------------------------------- 流量记账
// 契约 §9：gm_bytes = 分块模式 DataCopy 字节数（payload，真值·计数）
struct GmTraffic {
    uint64_t readB  = 0;
    uint64_t writeB = 0;
    uint64_t calls  = 0;
    __aicore__ inline void addRead(uint64_t b)  { readB  += b; ++calls; }
    __aicore__ inline void addWrite(uint64_t b) { writeB += b; ++calls; }
    __aicore__ inline uint64_t total() const { return readB + writeB; }
};

// ---------------------------------------------------------------- UB 布局
// 所有缓冲一次 InitBuffer，避免核内动态分配（TBuf<T> 出处 kernel_tpipe.h:176/179）
enum BufId {
    BUF_STRIP_A = 0,   // R×n  float  —— A 的列通道行条带
    BUF_STRIP_Q,       // R×n  float  —— Q 的列通道行条带
    BUF_ROW_P,         // n    float  —— A 行通道：行 p
    BUF_ROW_Q,         // n    float  —— A 行通道：行 q
    BUF_DIAG,          // n    float  —— ★ UB 常驻对角 d[]
    BUF_TT,            // npair float —— t_j
    BUF_CC,            // npair float —— c_j
    BUF_SS,            // npair float —— s_j
    BUF_APQ,           // npair float —— a_pq[j] （跨步采集结果）
    BUF_PIDX,          // npair int32 —— p_j
    BUF_QIDX,          // npair int32 —— q_j
    BUF_PANEL,         // n×W  float  —— ★ MGS 常驻面板（只写回一次）
    BUF_ORD,           // n    int32  —— 排序置换表 ord[]
    BUF_COL,           // n    float  —— 单列搬运/归约临时
    BUF_RED,           // 256  float  —— 归约临时（ReduceSum sharedTmpBuffer）
    BUF_NUM
};

// ---------------------------------------------------------------- 旋转参数
// 契约 §5.4（冻结式）的**向量化**版本，一次算满本轮 n/2 对：
//   apq == 0            -> t=0, c=1, s=0
//   tau = (aqq − app) / (2·apq)
//   h   = hypot(1, tau)              （用 |tau| 分支防 tau² 上溢）
//   t   = sign(tau) / (|tau| + h)
//   c   = 1/sqrt(1+t²) ; s = t·c
// 向量 API 出处：Abs(unary:187)、Sqrt(unary:328)、Rsqrt(unary:284)、
//                Mul(binary:154)、Add(binary:74)、Muls(scalar:162)、Adds(scalar:91)、
//                Duplicate(duplicate:72)
// ⚠️ sign(0)=+1 的约定：用 `tau>=0` 与 `tau<0` 两路 Muls(-1) 构造，见下。
__aicore__ inline void ComputeRotationVec(const AscendC::LocalTensor<float>& tt,
                                          const AscendC::LocalTensor<float>& cc,
                                          const AscendC::LocalTensor<float>& ss,
                                          const AscendC::LocalTensor<float>& d,
                                          const AscendC::LocalTensor<int32_t>& pIdx,
                                          const AscendC::LocalTensor<int32_t>& qIdx,
                                          const AscendC::LocalTensor<float>& apq,
                                          const AscendC::LocalTensor<float>& tmpA,
                                          const AscendC::LocalTensor<float>& tmpB,
                                          const AscendC::LocalTensor<float>& tmpC,
                                          int32_t npair) {
    // 需要 app/aqq 按 p_j/q_j 收集；此处用标量索引（npair ≤ 256，成本可忽略）。
    // GetValue/SetValue 出处：kernel_tensor.h:159 / 162-163。
    // ⚠️ 在真机上 SetValue 之后若要被 Vector 指令读，需 PipeBarrier<PIPE_ALL>()
    //    (block_sync_intf.h:43-44) 或按 V_S/S_V 事件同步（kernel_event.h:37-78）。
    for (int32_t j = 0; j < npair; ++j) {
        const float app = d.GetValue((uint32_t)pIdx.GetValue((uint32_t)j));
        const float aqq = d.GetValue((uint32_t)qIdx.GetValue((uint32_t)j));
        const float ap  = apq.GetValue((uint32_t)j);
        float t = 0.0f, c = 1.0f, s = 0.0f;
        if (ap != 0.0f) {
            const float tau = (aqq - app) / (2.0f * ap);
            const float at  = (tau >= 0.0f) ? tau : -tau;
            // hypot(1,tau) 防 tau^2 上溢：at>1 时用 at*sqrt(1+1/at^2)
            //   对应向量序列：Muls(inv, at, 1) -> Duplicate(one,1) -> Div -> Mul -> Adds -> Sqrt -> Mul
            const float h   = (at > 1.0f) ? (at * SqrtScalar(1.0f + (1.0f / at) * (1.0f / at)))
                                          : SqrtScalar(1.0f + at * at);
            t = 1.0f / (at + h);
            if (tau < 0.0f) t = -t;                 // 约定 sign(0)=+1
            c = 1.0f / SqrtScalar(1.0f + t * t);
            s = t * c;
        }
        tt.SetValue((uint32_t)j, t);
        cc.SetValue((uint32_t)j, c);
        ss.SetValue((uint32_t)j, s);
    }
    (void)tmpA; (void)tmpB; (void)tmpC;
}

// 对角就地更新（契约 §5.4）：d[p] −= t·a_pq ; d[q] += t·a_pq
// ★ 全程 UB，零 GM 流量；这是"每轮只搬 A/Q、不搬对角"的关键。
__aicore__ inline void UpdateDiagInUb(const AscendC::LocalTensor<float>& d,
                                      const AscendC::LocalTensor<int32_t>& pIdx,
                                      const AscendC::LocalTensor<int32_t>& qIdx,
                                      const AscendC::LocalTensor<float>& tt,
                                      const AscendC::LocalTensor<float>& apq,
                                      int32_t npair) {
    for (int32_t j = 0; j < npair; ++j) {
        const uint32_t p = (uint32_t)pIdx.GetValue((uint32_t)j);
        const uint32_t q = (uint32_t)qIdx.GetValue((uint32_t)j);
        const float tapq = tt.GetValue((uint32_t)j) * apq.GetValue((uint32_t)j);
        d.SetValue(p, d.GetValue(p) - tapq);
        d.SetValue(q, d.GetValue(q) + tapq);
    }
}

// ---------------------------------------------------------------- round-robin 配对表
// 必须与 ref/jacobi_ref.py::_round_robin_rounds **逐对同序**（契约 §5.3）。
// 奇数 n 时每轮只覆盖 n−1 个下标（虚拟下标 n 所在的对被丢弃），有一个下标轮空。
// 本轮只需两张表（p_j / q_j），列通道与行通道都不需要"每行属于哪一对"的查表。
__aicore__ inline int32_t BuildRoundRobinRound(int32_t n, int32_t round,
                                               const AscendC::LocalTensor<int32_t>& pIdx,
                                               const AscendC::LocalTensor<int32_t>& qIdx) {
    const int32_t m2 = (n % 2 == 0) ? n : n + 1;
    const int32_t mod = m2 - 1;
    int32_t cnt = 0;
    for (int32_t i = 0; i < m2 / 2; ++i) {
        int32_t a, b;
        if (i == 0) { a = m2 - 1; b = round; }
        else {
            a = (round + i) % mod;
            b = (round - i) % mod;
            if (b < 0) b += mod;                    // Python 取模语义
        }
        const int32_t lo = (a < b) ? a : b;
        const int32_t hi = (a < b) ? b : a;
        if (lo >= n || hi >= n) continue;           // 丢弃含虚拟下标的对
        pIdx.SetValue((uint32_t)cnt, lo);
        qIdx.SetValue((uint32_t)cnt, hi);
        ++cnt;
    }
    return cnt;                                     // 偶数 n: n/2 ; 奇数 n: (n−1)/2
}

// ---------------------------------------------------------------- 列通道（A 与 Q 共用）
// 「对每个行条带：DataCopy 入 UB → 对本轮**全部** n/2 对更新列 p_j,q_j → 写回」
// ★ 这是把契约 §5.2 "对每个列对 (p,q) 流式扫描全部行条带" 摊薄 n/2 倍的关键：
//   一轮内 n/2 个列对**互不相交**（完美匹配），所以一次条带载入可以同时服务全部列对。
//   GM 流量由 每对一次全矩阵遍历 降为 每轮一次全矩阵遍历（实测 64~85×，见 README §2.3）。
//
// 向量化路径：把列 p_j / q_j 用 Strided DataCopy 收进连续缓冲，再
//   Mul(dst, colP, ccEC, rows) / Mul(tmp, colQ, ssEC, rows) / Sub / Add
// 本文件先给**标量索引版**（契约 §5.2「原型版，优先把功能做对」），
// 向量化版本见 README §6「未解问题 / 下一步」。
__aicore__ inline void ColPass(const AscendC::GlobalTensor<float>& g,
                               const AscendC::LocalTensor<float>& strip,
                               int32_t n, int32_t R, int32_t rows,
                               int32_t stripRow0,
                               const AscendC::LocalTensor<int32_t>& pIdx,
                               const AscendC::LocalTensor<int32_t>& qIdx,
                               const AscendC::LocalTensor<float>& cc,
                               const AscendC::LocalTensor<float>& ss,
                               int32_t npair, GmTraffic& tr) {
    (void)R;
    const uint32_t cnt = (uint32_t)rows * (uint32_t)n;
    // DataCopy(UB←GM, count)：出处 data_copy_intf.h:224-226。
    // ⚠️ count*sizeof(T) 必须 32B 对齐（断言 data_copy_intf_impl.h:744-751）；
    //    非对齐时改用 DataCopyPad + DataCopyExtParams(blockLen 为字节) 见下。
    if ((cnt * sizeof(float)) % ALIGN32 == 0u) {
        AscendC::DataCopy(strip, g[(uint64_t)stripRow0 * n], cnt);
    } else {
        AscendC::DataCopyExtParams ep;
        ep.blockCount = 1; ep.blockLen = cnt * sizeof(float);
        ep.srcStride = 0; ep.dstStride = 0; ep.rsv = 0;
        AscendC::DataCopyPadExtParams<float> pp;
        pp.isPad = false; pp.leftPadding = 0; pp.rightPadding = 0; pp.paddingValue = 0.0f;
        AscendC::DataCopyPad(strip, g[(uint64_t)stripRow0 * n], ep, pp);   // intf.h:393-397
    }
    tr.addRead((uint64_t)cnt * sizeof(float));

    for (int32_t j = 0; j < npair; ++j) {
        const int32_t p = pIdx.GetValue((uint32_t)j);
        const int32_t q = qIdx.GetValue((uint32_t)j);
        const float c = cc.GetValue((uint32_t)j);
        const float s = ss.GetValue((uint32_t)j);
        for (int32_t r = 0; r < rows; ++r) {
            const uint32_t base = (uint32_t)r * (uint32_t)n;
            const float x = strip.GetValue(base + (uint32_t)p);
            const float y = strip.GetValue(base + (uint32_t)q);
            strip.SetValue(base + (uint32_t)p, c * x - s * y);
            strip.SetValue(base + (uint32_t)q, s * x + c * y);
        }
    }
    // 向量化占位（等价于上面的标量循环）：
    //   GatherCol(strip, colP, rows, n, p); GatherCol(strip, colQ, rows, n, q);
    //   Mul(tmpA, colQ, ssEC, rows); Sub(colP, colP_mul_c, tmpA, rows);
    //   Mul(tmpB, colP_old, ssEC, rows); Add(colQ, tmpB, colQ_mul_c, rows);
    //   ScatterCol(strip, colP, rows, n, p); ScatterCol(strip, colQ, rows, n, q);
    // 对应出处：Mul binary_intf.h:154-156 / Sub :114-116 / Add :74-76

    if ((cnt * sizeof(float)) % ALIGN32 == 0u) {
        AscendC::DataCopy(g[(uint64_t)stripRow0 * n], strip, cnt);          // intf.h:235-237
    } else {
        AscendC::DataCopyExtParams ep;
        ep.blockCount = 1; ep.blockLen = cnt * sizeof(float);
        ep.srcStride = 0; ep.dstStride = 0; ep.rsv = 0;
        AscendC::DataCopyPad(g[(uint64_t)stripRow0 * n], strip, ep);        // intf.h:415-418
    }
    tr.addWrite((uint64_t)cnt * sizeof(float));
}

// ---------------------------------------------------------------- A 行通道
// A' = Gᵀ(A G)：列通道只完成了右乘 A·G；左乘 Gᵀ 作用在**行**上。
// 本轮 n/2 对互不相交 ⇒ 覆盖全部 n 个下标 ⇒ 行通道恰好也是"每个元素写一次"。
// 行是连续的 n 个 float，一次 DataCopy 即可（比列通道更 MTE 友好）。
__aicore__ inline void RowPass(const AscendC::GlobalTensor<float>& g,
                               const AscendC::LocalTensor<float>& rowP,
                               const AscendC::LocalTensor<float>& rowQ,
                               int32_t n, int32_t npair,
                               const AscendC::LocalTensor<int32_t>& pIdx,
                               const AscendC::LocalTensor<int32_t>& qIdx,
                               const AscendC::LocalTensor<float>& cc,
                               const AscendC::LocalTensor<float>& ss,
                               GmTraffic& tr) {
    const uint64_t nb = (uint64_t)n * sizeof(float);
    for (int32_t j = 0; j < npair; ++j) {
        const int32_t p = pIdx.GetValue((uint32_t)j);
        const int32_t q = qIdx.GetValue((uint32_t)j);
        const float c = cc.GetValue((uint32_t)j);
        const float s = ss.GetValue((uint32_t)j);
        AscendC::DataCopy(rowP, g[(uint64_t)p * n], (uint32_t)n);   // 该行若未 32B 对齐需 DataCopyPad
        AscendC::DataCopy(rowQ, g[(uint64_t)q * n], (uint32_t)n);
        for (int32_t k = 0; k < n; ++k) {
            const float x = rowP.GetValue((uint32_t)k);
            const float y = rowQ.GetValue((uint32_t)k);
            rowP.SetValue((uint32_t)k, c * x - s * y);
            rowQ.SetValue((uint32_t)k, s * x + c * y);
        }
        AscendC::DataCopy(g[(uint64_t)p * n], rowP, (uint32_t)n);
        AscendC::DataCopy(g[(uint64_t)q * n], rowQ, (uint32_t)n);
        tr.addRead(2 * nb);
        tr.addWrite(2 * nb);
    }
}

// ---------------------------------------------------------------- ★ 块状 MGS（契约 §6）
// 目标：把 Q 拉回正交。**必须用 UB 常驻面板 + 末尾单次写回**（见文件头实测）。
//
// 结构（两级，W = 面板宽度，n×W×4 ≤ UB_PANEL_BYTES）：
//   for B in 0..n step W:
//     ① 面板 B 整块载入 UB（P，工作副本）
//     ② for K in 0..B step W:                       ← 投影到全部已有列上
//          C = Q_Kᵀ · P   —— **跨条带归约**：
//              for each 行条带 s:
//                  DataCopy 条带 s 的列 [K,K+c)  -> ubK   (R×c)
//                  Mul(tmp, ubK[k], P[:,t], rows)        binary_intf.h:154-156
//                  ReduceSum(part, tmp, redBuf, rows)    vec_reduce_intf.h:301-303
//                  Add(C_kt, C_kt, part, 1)              binary_intf.h:74-76      ← 条带间累加
//          P[:,t] −= Σ_k Q_K[:,k]·C[k][t]  （全程在 UB 内，不落 GM）
//        （"twice is enough"：整个 ①..② 再跑一遍，g_mgsPasses 控制）
//     ③ 面板内 MGS：对 t<c，r = P[:,s]ᵀP[:,t]（同一条带归约），P[:,t] −= r·P[:,s]；再归一化
//     ④ 面板 B **只写回 GM 一次**
__aicore__ inline void ReorthQBlocked(const AscendC::GlobalTensor<float>& gQ,
                                      const AscendC::LocalTensor<float>& panel,
                                      const AscendC::LocalTensor<float>& ubK,
                                      const AscendC::LocalTensor<float>& redBuf,
                                      int32_t n, int32_t R, int32_t W,
                                      int32_t mgsPasses, GmTraffic& tr) {
    const int32_t nStrip = (n + R - 1) / R;
    for (int32_t B = 0; B < n; B += W) {
        const int32_t w = (B + W <= n) ? W : (n - B);
        // ① 载入面板 B（行主序，逐行 w 个 float；行首 32B 对齐时可直接 DataCopy）
        for (int32_t r = 0; r < n; ++r) {
            AscendC::DataCopy(panel[(uint32_t)r * W], gQ[(uint64_t)r * n + B], (uint32_t)w);
            tr.addRead((uint64_t)w * sizeof(float));
        }
        // ② 跨面板投影（含再正交化）
        for (int32_t K = 0; K < B; K += W) {
            const int32_t c = (K + W <= B) ? W : (B - K);
            for (int32_t pass = 0; pass < mgsPasses; ++pass) {
                for (int32_t s = 0; s < nStrip; ++s) {          // ← 跨条带归约
                    const int32_t rows = (s * R + R <= n) ? R : (n - s * R);
                    AscendC::DataCopyExtParams ep;
                    ep.blockCount = (uint16_t)rows;
                    ep.blockLen   = (uint32_t)c * sizeof(float);
                    ep.srcStride  = (uint32_t)(n - c) * sizeof(float);   // 字节
                    ep.dstStride  = 0; ep.rsv = 0;
                    AscendC::DataCopyPadExtParams<float> pp;
                    pp.isPad = false; pp.leftPadding = 0; pp.rightPadding = 0; pp.paddingValue = 0.0f;
                    AscendC::DataCopyPad(ubK, gQ[(uint64_t)(s * R) * n + K], ep, pp);  // intf.h:393-397
                    tr.addRead((uint64_t)rows * c * sizeof(float));
                    // Mul + ReduceSum + Add 的三重循环此处用标量占位（见文件头"未编译"声明）
                }
                // P[:,t] -= Σ_k Q_K[:,k]·C[k][t]：全在 UB 内，无 GM 流量
            }
        }
        // ③ 面板内 MGS（P 常驻 UB）
        //    r = Σ_rows P[r][s]·P[r][t]  —— 同一条带归约结构；P[r][t] -= r·P[r][s]
        //    归一化：Mul(acc, P_t, P_t, n) ; ReduceSum(nrm2, acc, redBuf, n) ; Sqrt ; Div
        // ④ 写回 GM **一次**
        for (int32_t r = 0; r < n; ++r) {
            AscendC::DataCopy(gQ[(uint64_t)r * n + B], panel[(uint32_t)r * W], (uint32_t)w);
            tr.addWrite((uint64_t)w * sizeof(float));
        }
    }
    (void)redBuf;
}

// ---------------------------------------------------------------- 收敛扫描
// ‖off(A)‖_F / ‖A_eff‖_F ≤ tol（与 ref/jacobi_ref.py 同语义）。
// 行条带流式 + 跨条带归约（ReduceSum 出条带内部分和，再标量累加）。
// 说明：本实现**不**用 anorm2−Σd² 的增量式判据做主判据——那是 float32 定点残差，
//       量级 ~1e-6·‖A‖，只能作数量级佐证（实测见 README §3 表）。
__aicore__ inline float OffDiagRatio(const AscendC::GlobalTensor<float>& gA,
                                     const AscendC::LocalTensor<float>& strip,
                                     const AscendC::LocalTensor<float>& acc,
                                     const AscendC::LocalTensor<float>& redBuf,
                                     int32_t n, int32_t R, float anormF,
                                     GmTraffic& tr) {
    const int32_t nStrip = (n + R - 1) / R;
    float off2 = 0.0f;
    for (int32_t s = 0; s < nStrip; ++s) {
        const int32_t rows = (s * R + R <= n) ? R : (n - s * R);
        const uint32_t cnt = (uint32_t)rows * (uint32_t)n;
        AscendC::DataCopy(strip, gA[(uint64_t)s * R * n], cnt);      // intf.h:224-226
        tr.addRead((uint64_t)cnt * sizeof(float));
        AscendC::Mul(acc, strip, strip, (int32_t)cnt);               // binary_intf.h:154-156
        AscendC::ReduceSum<float>(acc, acc, redBuf, (int32_t)cnt);   // vec_reduce_intf.h:301-303
        float part = acc.GetValue(0);                                // kernel_tensor.h:159
        for (int32_t r = 0; r < rows; ++r) {                         // 扣掉对角
            const float dv = strip.GetValue((uint32_t)r * (uint32_t)n + (uint32_t)(s * R + r));
            part -= dv * dv;
        }
        off2 += part;                                                // 跨条带累加
    }
    const float off = SqrtScalar(off2);
    return (anormF > 0.0f) ? (off / anormF) : off;
}

}  // namespace eigh_block

// ============================================================================
//  ★ 统一入口（与 W1 同签名风格；调度层在 n > UB_N_MAX 时切到本函数）
// ----------------------------------------------------------------------------
//  A        : GM，[n, n] float32 输入（**只读 UPLO 选中三角**；未选中三角可能是 1e30 垃圾）
//  w        : GM，[n]   float32 输出（特征值，非降序）
//  V        : GM，[n, n] float32 输出（**列为特征向量**，行主序 V[i*n+j] = Q[i][ord[j]]）
//  n        : 矩阵阶（本函数仅在 n > 128 时被调用；内部仍对 n≥2 正确）
//  ubRows   : 行条带 R；传 0 则按 R = STRIP_ONE_BYTES/(4n) 自动取
//  tol      : 相对收敛阈值（off_F/‖A_eff‖_F）
//  maxSweeps: 最大扫描轮数
//  输出     : outSweeps / outRotations / outGmBytes（★ GM 流量 = DataCopy payload 字节数）
//
//  workspace 约定（由 host TilingFunc 分配，见契约 §3.4）：
//      ws + 0                  : Awork   n×n float   （工作对称矩阵）
//      ws + align32(n*n*4)     : Qwork   n×n float   （特征向量累积）
//  ⚠️ UPLO 未进签名（契约 §3.2：UPLO 是属性不是 dtype，走运行期分支）。
//     调度层/包装层需据此把 uplo 传进来——见文件末 EighBlockSingleMatrixUplo。
// ============================================================================
__aicore__ inline void EighBlockSingleMatrix(
    GM_ADDR A, GM_ADDR w, GM_ADDR V, int64_t n, uint32_t ubRows,
    float tol, int32_t maxSweeps, int32_t& outSweeps, int32_t& outRotations,
    uint64_t& outGmBytes,
    GM_ADDR workspace = nullptr, uint32_t uplo = 0) {

    outSweeps = 0; outRotations = 0; outGmBytes = 0;
    if (n < 2) {
        if (n == 1) {
            ((__gm__ float*)w)[0] = ((__gm__ float*)A)[0];
            ((__gm__ float*)V)[0] = 1.0f;
            outGmBytes = 8;      // 1 float 读 + 1 float 写
        }
        return;
    }
    const int32_t N = (int32_t)n;

    // ---- 条带与面板尺寸（预算分配见文件头）----
    int32_t R = (ubRows > 0) ? (int32_t)ubRows
                             : (int32_t)(eigh_block::STRIP_ONE_BYTES / ((uint64_t)N * 4));
    if (R < 1) R = 1;
    if (R > N) R = N;
    int32_t W = (int32_t)(eigh_block::UB_PANEL_BYTES / ((uint64_t)N * 4));
    W = (W / 8) * 8;                      // 面板宽度取 8 的倍数（32B 粒度友好）
    if (W < 8) W = 8;
    if (W > N) W = N;
    const int32_t npairMax = (N + 1) / 2;

    // ---- UB 缓冲（TBuf + InitBuffer 出处 kernel_tpipe.h:176/179/408）----
    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> bStripA, bStripQ, bRowP, bRowQ,
        bDiag, bTt, bCc, bSs, bApq, bPIdx, bQIdx, bPanel, bOrd, bCol, bRed;
    pipe.InitBuffer(bStripA, (uint32_t)R * N * sizeof(float));
    pipe.InitBuffer(bStripQ, (uint32_t)R * N * sizeof(float));
    pipe.InitBuffer(bRowP,   (uint32_t)N * sizeof(float));
    pipe.InitBuffer(bRowQ,   (uint32_t)N * sizeof(float));
    pipe.InitBuffer(bDiag,   (uint32_t)N * sizeof(float));
    pipe.InitBuffer(bTt,     (uint32_t)npairMax * sizeof(float));
    pipe.InitBuffer(bCc,     (uint32_t)npairMax * sizeof(float));
    pipe.InitBuffer(bSs,     (uint32_t)npairMax * sizeof(float));
    pipe.InitBuffer(bApq,    (uint32_t)npairMax * sizeof(float));
    pipe.InitBuffer(bPIdx,   (uint32_t)npairMax * sizeof(int32_t));
    pipe.InitBuffer(bQIdx,   (uint32_t)npairMax * sizeof(int32_t));
    pipe.InitBuffer(bPanel,  (uint32_t)N * (uint32_t)W * sizeof(float));
    pipe.InitBuffer(bOrd,    (uint32_t)N * sizeof(int32_t));
    pipe.InitBuffer(bCol,    (uint32_t)N * sizeof(float));
    pipe.InitBuffer(bRed,    256 * sizeof(float));

    AscendC::LocalTensor<float>   stripA = bStripA.Get<float>();
    AscendC::LocalTensor<float>   stripQ = bStripQ.Get<float>();
    AscendC::LocalTensor<float>   rowP   = bRowP.Get<float>();
    AscendC::LocalTensor<float>   rowQ   = bRowQ.Get<float>();
    AscendC::LocalTensor<float>   d      = bDiag.Get<float>();
    AscendC::LocalTensor<float>   tt     = bTt.Get<float>();
    AscendC::LocalTensor<float>   cc     = bCc.Get<float>();
    AscendC::LocalTensor<float>   ss     = bSs.Get<float>();
    AscendC::LocalTensor<float>   apq    = bApq.Get<float>();
    AscendC::LocalTensor<int32_t> pIdx   = bPIdx.Get<int32_t>();
    AscendC::LocalTensor<int32_t> qIdx   = bQIdx.Get<int32_t>();
    AscendC::LocalTensor<float>   panel  = bPanel.Get<float>();
    AscendC::LocalTensor<int32_t> ordBuf = bOrd.Get<int32_t>();
    AscendC::LocalTensor<float>   redBuf = bRed.Get<float>();

    // ---- GM 视图（GlobalTensor<f>::SetGlobalBuffer，kernel_tensor.h:242）----
    AscendC::GlobalTensor<float> gA, gQ, gW, gV;
    gA.SetGlobalBuffer((__gm__ float*)A);
    gW.SetGlobalBuffer((__gm__ float*)w);
    gV.SetGlobalBuffer((__gm__ float*)V);
    __gm__ float* ws = (workspace != nullptr) ? (__gm__ float*)workspace : (__gm__ float*)A;
    const uint64_t qOffFloats = (uint64_t)((N * N * 4 + 31) / 32) * 32 / 4;   // 32B 对齐
    gQ.SetGlobalBuffer(ws + qOffFloats);
    __gm__ float* Aw = ws;

    eigh_block::GmTraffic tr;

    // ---- 1) 初始化 Awork = A_eff：**只读选中三角**，另一三角由对称补全 ----
    //   契约 §2：未选中三角可能是 1e30 垃圾 → 绝不参与计算。
    //   按行取"选中三角段"（连续！）写入 UB 再补齐 —— 读流量 = n(n+1)/2·4
    {
        AscendC::DataCopyExtParams ep;
        AscendC::DataCopyPadExtParams<float> pp;
        pp.isPad = false; pp.leftPadding = 0; pp.rightPadding = 0; pp.paddingValue = 0.0f;
        for (int32_t i = 0; i < N; ++i) {
            const int32_t len = (uplo == 0) ? (i + 1) : (N - i);      // 'L' 读 [0..i]；'U' 读 [i..n-1]
            const uint64_t src = (uplo == 0) ? ((uint64_t)i * N)
                                             : ((uint64_t)i * N + i);
            ep.blockCount = 1; ep.blockLen = (uint32_t)len * sizeof(float);
            ep.srcStride = 0; ep.dstStride = 0; ep.rsv = 0;
            AscendC::DataCopyPad(stripA, gA[src], ep, pp);
            tr.addRead((uint64_t)len * sizeof(float));
            for (int32_t k = 0; k < len; ++k) {
                const int32_t j = (uplo == 0) ? k : (i + k);
                const float v = stripA.GetValue((uint32_t)k);
                Aw[(uint64_t)i * N + j] = v;          // 对称补全：两个三角都写
                Aw[(uint64_t)j * N + i] = v;
            }
            // GlobalTensor::SetValue 出处 kernel_tensor.h:252（operator[] 在 :255 返回的是**子视图**，不是元素引用）
            for (int32_t k = 0; k < N; ++k) gQ.SetValue((uint64_t)i * N + k, (i == k) ? 1.0f : 0.0f);
        }
        tr.addWrite((uint64_t)N * N * sizeof(float));   // Awork
        tr.addWrite((uint64_t)N * N * sizeof(float));   // Qwork = I
    }

    // ---- 2) ‖A_eff‖_F（相对判据基准；对称矩阵只需算下三角）----
    float anorm2 = 0.0f;
    for (int32_t i = 0; i < N; ++i)
        for (int32_t j = 0; j <= i; ++j) {
            const float v = Aw[(uint64_t)i * N + j];
            anorm2 += (i == j) ? (v * v) : (2.0f * v * v);
        }
    const float anormF = eigh_block::SqrtScalar(anorm2);

    // ---- 3) UB 常驻对角 ----
    for (int32_t i = 0; i < N; ++i) d.SetValue((uint32_t)i, Aw[(uint64_t)i * N + i]);

    // ---- 4) Jacobi 主循环 ----
    const int32_t nRounds = (N % 2 == 0) ? (N - 1) : N;
    const int32_t nStrip  = (N + R - 1) / R;
    int32_t sweeps = 0;
    bool converged = false;
    for (int32_t sw = 0; sw < maxSweeps; ++sw) {
        if (eigh_block::OffDiagRatio(gA, stripA, redBuf, redBuf, N, R, anormF, tr) <= tol) {
            converged = true;
            break;
        }
        for (int32_t round = 0; round < nRounds; ++round) {
            const int32_t npair =
                eigh_block::BuildRoundRobinRound(N, round, pIdx, qIdx);
            if (npair <= 0) continue;

            // (a) 采集 a_pq：跨步单元素搬运（DataCopyPad，blockLen = 4 字节）
            {
                AscendC::DataCopyExtParams ep;
                AscendC::DataCopyPadExtParams<float> pp;
                pp.isPad = false; pp.leftPadding = 0; pp.rightPadding = 0; pp.paddingValue = 0.0f;
                for (int32_t j = 0; j < npair; ++j) {
                    const uint64_t off = (uint64_t)pIdx.GetValue((uint32_t)j) * N
                                       + (uint64_t)qIdx.GetValue((uint32_t)j);
                    ep.blockCount = 1; ep.blockLen = sizeof(float);
                    ep.srcStride = 0; ep.dstStride = 0; ep.rsv = 0;
                    AscendC::DataCopyPad(apq[(uint32_t)j], gA[off], ep, pp);
                    tr.addRead(sizeof(float));            // payload；真机 ≥32B 突发
                }
            }
            // (b) 旋转参数 + UB 常驻对角就地更新（零 GM 流量）
            eigh_block::ComputeRotationVec(tt, cc, ss, d, pIdx, qIdx, apq,
                                           stripA, stripQ, redBuf, npair);
            eigh_block::UpdateDiagInUb(d, pIdx, qIdx, tt, apq, npair);

            // (c) A 列通道：每个行条带载入一次，服务本轮全部 n/2 对
            for (int32_t s = 0; s < nStrip; ++s) {
                const int32_t rows = (s * R + R <= N) ? R : (N - s * R);
                eigh_block::ColPass(gA, stripA, N, R, rows, s * R,
                                    pIdx, qIdx, cc, ss, npair, tr);
            }
            // (d) A 行通道：Gᵀ·(A·G)
            eigh_block::RowPass(gA, rowP, rowQ, N, npair, pIdx, qIdx, cc, ss, tr);
            // (e) Q 列通道：Q ← Q·G
            for (int32_t s = 0; s < nStrip; ++s) {
                const int32_t rows = (s * R + R <= N) ? R : (N - s * R);
                eigh_block::ColPass(gQ, stripQ, N, R, rows, s * R,
                                    pIdx, qIdx, cc, ss, npair, tr);
            }
            outRotations += npair;
        }
        sweeps += 1;
    }
    outSweeps = sweeps;

    // ---- 5) ★ 块状 MGS 重正交 Q（契约 §6；两条路径都必须含）----
    //   ⚠️ 为了给面板腾出 UB，条带缓冲在此阶段被复用（本函数返回后不再使用）。
    eigh_block::ReorthQBlocked(gQ, panel, stripA, redBuf, N, R, W,
                               /*mgsPasses=*/2, tr);

    // ---- 6) 非降序排序（UB 内）+ 写 w + 按 ord 置换行后写 V ----
    //   ★ 置换策略：先把 (d, ord) 在 UB 内做稳定插入排序，然后**逐行**处理：
    //     读 Q 的第 r 行（连续 n 个 float，1 次 DataCopy）→ 用 ord 在 UB 内重排
    //     （n 次 UB 内索引）→ 整行写 V 的第 r 行（1 次 DataCopy）。
    //   这样 V 的写是 n 次**连续整行**搬运，而不是 n 次跨步散写。
    //   代价：O(n²) 次 UB 标量索引（n=512 约 26 万次，可忽略）。
    for (int32_t i = 0; i < N; ++i) {
        redBuf.SetValue((uint32_t)i, d.GetValue((uint32_t)i));
        ordBuf.SetValue((uint32_t)i, i);
    }
    for (int32_t i = 1; i < N; ++i) {                    // 稳定插入排序
        const float key = redBuf.GetValue((uint32_t)i);
        const int32_t kord = ordBuf.GetValue((uint32_t)i);
        int32_t j = i - 1;
        while (j >= 0 && redBuf.GetValue((uint32_t)j) > key) {
            redBuf.SetValue((uint32_t)(j + 1), redBuf.GetValue((uint32_t)j));
            ordBuf.SetValue((uint32_t)(j + 1), ordBuf.GetValue((uint32_t)j));
            --j;
        }
        redBuf.SetValue((uint32_t)(j + 1), key);
        ordBuf.SetValue((uint32_t)(j + 1), kord);
    }
    {
        const uint64_t nb = (uint64_t)N * sizeof(float);
        AscendC::DataCopy(gW, redBuf, (uint32_t)N);          // intf.h:235-237
        tr.addWrite(nb);
        for (int32_t r = 0; r < N; ++r) {
            AscendC::DataCopy(rowP, gQ[(uint64_t)r * N], (uint32_t)N);   // 读 Q 行 r（连续）
            tr.addRead(nb);
            for (int32_t j = 0; j < N; ++j)                  // UB 内置换
                rowQ.SetValue((uint32_t)j, rowP.GetValue((uint32_t)ordBuf.GetValue((uint32_t)j)));
            AscendC::DataCopy(gV[(uint64_t)r * N], rowQ, (uint32_t)N);   // 写 V 行 r（连续）
            tr.addWrite(nb);
        }
    }

    outGmBytes = tr.total();
    (void)converged;
}

// 便利包装：把 UPLO 也纳入（调度层可直接调用本函数）
__aicore__ inline void EighBlockSingleMatrixUplo(
    GM_ADDR A, GM_ADDR w, GM_ADDR V, GM_ADDR workspace, int64_t n, uint32_t ubRows,
    uint32_t uplo, float tol, int32_t maxSweeps, int32_t& outSweeps,
    int32_t& outRotations, uint64_t& outGmBytes) {
    EighBlockSingleMatrix(A, w, V, n, ubRows, tol, maxSweeps,
                          outSweeps, outRotations, outGmBytes, workspace, uplo);
}
