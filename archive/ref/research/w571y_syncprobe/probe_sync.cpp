/**
 * probe_sync.cpp —— 合成同步探针 kernel（Pyramid / AscendC）
 *
 * 目的：只复刻「循环 N 次 × 每次 M 条向量指令 + K 对同步」这一个形状，
 *       不含任何业务算法、不含任何数值命题、只做计时。
 *
 * 配置全部来自 GM（不用标量表量、不用 tiling），所以一份二进制覆盖全部配置：
 *   cfg[0] = N    迭代次数
 *   cfg[1] = M    每迭代的向量指令条数（M=0 即「纯同步探针」）
 *   cfg[2] = K    每迭代的显式同步对数
 *   cfg[3] = REP  每条向量指令的 repeat 数（1..8）
 *   cfg[4] = VAR  0=无同步  1=V_S  2=S_V  3=PIPE_V barrier（同 pipe 排空）
 *   cfg[5] = SEM  0=结构同步（默认）  1=真数据依赖同步（验证臂）
 *   cfg[6] = TAG  调用者自定义，kernel 不读（只落盘到 out），便于对号
 *   cfg[7] = BLK  blockDim，kernel 不读（只落盘到 out）
 *   cfg[8] = S    每迭代的标量工作旋钮（S 条依赖链浮点乘加）
 *
 * 为什么要有 S（这是本探针最关键的一处反直觉设计）：
 *   两次采样相减得到的 τ 并不等于「SetFlag 这条指令本身的价」。因为排水本身
 *   不增加向量工作量，它只是**取消了标量与向量的重叠**。所以 K=0→K>0 的差
 *   真实含义是「被暴露出来的、不再重叠的那段时间」。若迭代里除了向量指令
 *   没有别的活，那段时间就只剩 flag 往返（几十拍），测出来的 τ 会假性地近零，
 *   对解释真 kernel 的 +7.96 毫无用处。
 *   因此必须把「标量工作」做成可扫的旋钮 S，再比 τ(S=96)/τ(S=0)：
 *     τ 随 S 涨  ⇒ 同步价 = 标量暴露时间（与真 kernel 的 58 条/步同源）
 *     τ 不随 S 涨 ⇒ 同步价另有机制（队列排水 / 槽位常数 / flag 往返）
 *
 * 三条硬性抗优化（缺一条整个测量就作废）：
 *   ① 循环里有真实标量工作：acc += inG.GetValue(n & 1)（PIPE_S 的 GM 标量读，
 *      索引随 n 变 ⇒ 不能被提升到循环外）。它同时让「标量发射口」被占用，
 *      形状上与真 kernel 的「标量读」一致。
 *   ② 循环后把整块 UB DataCopy 回 GM ⇒ 向量结果必须真算出来，链不能被 DCE。
 *   ③ acc 落 GM ⇒ 标量读链必须真执行。
 *
 * 刻意「不」做的事：
 *   · 循环内不做任何「向量算完 → 标量读 UB」的动作（SEM=0 时）。因为编译器会
 *     自动补一对 V_S，那会把 K=0 基线污染掉。唯一例外是 SEM=1 的验证臂。
 *   · 用中立的低层 API（mask + repeatTimes + BinaryRepeatParams），一次调用
 *     = 一条向量指令，不让「高级接口内部展开成几条指令」成为未知量。
 *   · 不用 MulAddDst（真机 FMA 融合未证），只用单一 Add。
 */

#include "kernel_operator.h"

using namespace AscendC;

namespace probe {

    // fp32：一个 repeat = 64 元素 = 256 B = 8 个 32 B block
    constexpr int32_t kElemsPerRep = 64;
    constexpr int32_t kMaxRep      = 8;
    constexpr int32_t kTileElems   = kElemsPerRep * kMaxRep;   // 512 float = 2 KB / 张量
    constexpr int32_t kLanes       = 4;                        // 互不依赖的向量链数
    constexpr int32_t kBufPerLane  = 2;                        // 每链 ping-pong
    constexpr int32_t kNumBuf      = kLanes * kBufPerLane;     // 8 张量
    constexpr int32_t kTotalElems  = kNumBuf * kTileElems;     // 4096 float = 16 KB
    constexpr int32_t kTailElems   = 8;
    constexpr int32_t kCfgLen      = 16;

    enum CfgIdx {
        CFG_N = 0, CFG_M = 1, CFG_K = 2, CFG_REP = 3,
        CFG_VARIANT = 4, CFG_SEM = 5, CFG_TAG = 6, CFG_BLOCKDIM = 7,
        CFG_S = 8
    };

    enum Variant {
        V_NONE       = 0,   // 纯向量 baseline
        V_VS         = 1,   // PIPE_V 发 → PIPE_S 等（我们最关心的那个）
        V_SV         = 2,   // PIPE_S 发 → PIPE_V 等（对照：应为近零）
        V_BARRIER_V  = 3    // PipeBarrier<PIPE_V>（同 pipe 排空，官方并列手段）
    };

    __aicore__ inline int32_t Clamp(int32_t v, int32_t lo, int32_t hi)
    {
        return (v < lo) ? lo : ((v > hi) ? hi : v);
    }
}

extern "C" __global__ __aicore__ void probe_sync(GM_ADDR inGm, GM_ADDR outGm, GM_ADDR cfgGm)
{
    using namespace probe;

    // ---------- 0. 读配置（一次 GM 标量读，在计时区之外） ----------
    GlobalTensor<int32_t> cfgG;
    cfgG.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cfgGm), kCfgLen);

    const int32_t N   = Clamp(cfgG.GetValue(CFG_N), 0, 4096);
    const int32_t M   = Clamp(cfgG.GetValue(CFG_M), 0, 256);
    const int32_t K   = Clamp(cfgG.GetValue(CFG_K), 0, 4);
    const int32_t rep = Clamp(cfgG.GetValue(CFG_REP), 1, kMaxRep);
    const int32_t var = Clamp(cfgG.GetValue(CFG_VARIANT), 0, 3);
    const int32_t sem = Clamp(cfgG.GetValue(CFG_SEM), 0, 1);
    const int32_t S   = Clamp(cfgG.GetValue(CFG_S), 0, 1024);

    GlobalTensor<float> inG;
    inG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inGm), 2);

    GlobalTensor<float> outG;
    outG.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm), kTotalElems);

    GlobalTensor<float> outTail;
    outTail.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outGm) + kTotalElems, kTailElems);

    // ---------- 1. UB 与初始化 ----------
    TPipe pipe;
    TBuf<TPosition::VECCALC> tbuf;
    pipe.InitBuffer(tbuf, (kTotalElems + kTailElems) * static_cast<int32_t>(sizeof(float)));

    LocalTensor<float> tile = tbuf.Get<float>();
    LocalTensor<float> tail = tile[kTotalElems];

    Duplicate(tile, 1.0f, kTotalElems);          // 向量初始化（一次性，在计时区之外）

    // ---------- 2. 计时区 ----------
    const uint64_t fullMask = ~0ULL;                              // 64 元素全开（fp32）
    const BinaryRepeatParams rp(1, 1, 1,
                                kElemsPerRep / 8,                 // dstRepStride = 8 block
                                kElemsPerRep / 8,                 // src0RepStride
                                kElemsPerRep / 8);                // src1RepStride

    float acc = 0.0f;
    // 标量旋钮用的两个系数：从 GM 取，保证运行期才可知（防常量折叠整条 S 链）
    const float kA = 1.0f + 1.0e-7f * static_cast<float>(cfgG.GetValue(CFG_REP));
    const float kB = 1.0e-7f * static_cast<float>(S + 1);


    for (int32_t n = 0; n < N; ++n) {
        // ---- M 条向量指令：kLanes 条互不依赖的链，链内 ping-pong ----
        for (int32_t m = 0; m < M; ++m) {
            const int32_t lane = m & (kLanes - 1);
            const int32_t slot = (m / kLanes) & (kBufPerLane - 1);
            LocalTensor<float> dst = tile[(lane * kBufPerLane + slot) * kTileElems];
            LocalTensor<float> src = tile[(lane * kBufPerLane + ((slot + 1) & 1)) * kTileElems];
            Add(dst, src, src, fullMask, static_cast<uint8_t>(rep), rp);
        }

        // ---- K 对显式同步 ----
        // 事件 id 用常量 EVENT_ID0：AscendC 的 SetFlag/WaitFlag 的 event id 是立即数，
        // 运行期索引不安全；顺序 set→wait→set→wait 复用同一个 id 是合法的。
        for (int32_t k = 0; k < K; ++k) {
            if (var == V_VS) {
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
            } else if (var == V_SV) {
                SetFlag<HardEvent::S_V>(EVENT_ID0);
                WaitFlag<HardEvent::S_V>(EVENT_ID0);
            } else if (var == V_BARRIER_V) {
                PipeBarrier<PIPE_V>();
            }
        }

        // ---- 标量工作（抗 DCE + 占住标量发射口） ----
        acc += inG.GetValue(n & 1);

        // ---- 标量工作旋钮 S：一条依赖链，不能被折叠/提升 ----
        if (S > 0) {
            for (int32_t s = 0; s <= S; ++s) {
                acc = acc * kA + kB;          // kA/kB 来自 GM，编译期不可知
            }
        }

        // ---- 可选：真数据依赖臂（编译器会额外补 V_S，本臂只用于「手写 pair 没被吃掉」的验证） ----
        if (sem != 0 && K > 0) {
            acc += tile.GetValue(0);
        }
    }

    // ---------- 3. 落盘（把两条链都钉成活的） ----------
    DataCopy(outG, tile, kTotalElems);
    tail.SetValue(0, acc);
    tail.SetValue(1, static_cast<float>(N));
    tail.SetValue(2, static_cast<float>(M));
    tail.SetValue(3, static_cast<float>(K));
    tail.SetValue(4, static_cast<float>(rep));
    tail.SetValue(5, static_cast<float>(var));
    tail.SetValue(6, cfgG.GetValue(CFG_TAG));
    DataCopy(outTail, tail, kTailElems);
}
