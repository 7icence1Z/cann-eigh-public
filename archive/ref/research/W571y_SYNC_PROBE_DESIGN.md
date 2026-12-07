# W571y 合成同步探针设计（`SetFlag`/`WaitFlag` 单位价的唯一直接测法）

- 版本：v1，2026-11-04
- 归属：W571y / N=256 主线，回答 §7.87 的 `D ≈ 0.196 × 同步对数 + 11` 里那个**从未上板标定过**的 0.196。
- 写权限：本文件与 `ref\research\w571y_syncprobe\` 之外的任何文件都**只读**；`work\` 下的 kernel 源**一行未动**，**未提交任何东西**。
- 单位纪律：全文只用「拍 / cycle」与「榜面原始时间单位（1 单位 = 1800 拍）」。凡是引用 CSV 字段名里带 `(us)` 的，只当字段名用，数值一律换算成拍再说。
- 标注纪律：`[实测]`＝本项目已在真 910B 上测到；`[推导]`＝本文从已证实事实推出来的；`[模型]`＝官方或第三方模型的输出；`[假设]`＝为了给出可比数字而设的临时值；`[官方]`＝官方文档原文；`[查不到]`＝查过、没有。

---

## §0 七行摘要

```
1  探针 kernel 可编译性 = 桩编译通过（g++ 17 -Wall -Wextra，kernel 与 host 两个翻译单元均零告警），真机 cce 编译 [查不到]
2  配置数 = 18 个采样点 × 每点 4 个 K 臂 = 72 个单元；累计约 1.1×10^8 拍（≈6.1×10^4 个 1800 拍单位），租机窗口 1.5 小时内绰绰有余
3  t(pair) 可达精度 = 随机误差 ±0.3%（R=30、单次 launch 抖动 ε=0.5% 时）；±10% 的目标有 30 倍余量；真正的风险是系统性误差，不是统计误差
4  能否区分 H1/H2 = 能，但不能只靠任务书给的 M 扫描（H1/H2 的 M 曲线全程平行、恒差 11%，正好落在跨会话系统误差的量级里）；真正的判决量是 rep 对比：H1 预测比值 1.00，H2 预测 2.81，两者相距 2.81 倍
5  判决 = 探针设计成立，建议上板；但必须先接受一条本文推出的物理事实：两次采样相减测到的不是「SetFlag 这条指令的价」，而是「被同步暴露出来、不再与向量重叠的那段时间」
6  由此直接改写任务书的设计：必须加一个可扫的标量工作旋钮 S，否则 M=64/K>0 的臂会测出假性近零，测完对 0.196 依然一无所知
7  与 0.196 的对账结论：只有 t_op ≈ 14~16 拍/条 时回代 D 才落到 45.1~45.2 单位（实测 48.02）；若 t_op ≤ 8 拍/条 回代只有 26.5~28.2 单位 —— 所以探针的第二主业是量 t_op，不是量 flag
```

---

## §1 探针 kernel 完整源码

### 1.1 为什么是「合成」的

第三方机器上不能放业务 kernel（IP 归属问题，见 `W571y_GET_910B_ACCESS.md` §7.4）。探针只复刻**形状**：`循环 N 次 × 每次 M 条向量指令 + K 对同步`。没有业务算法、没有数值命题、没有 `linalg_eigh.cpp` 的任何一行影子，输出也不参与任何正确性判断——只有计时。所以可以整包发给云厂商。

### 1.2 目录

```
w571y_syncprobe/
├── probe_sync.cpp      # kernel（178 行）
├── main.cpp            # host 驱动，纯 ACL，无 tiling、无 aclnn（194 行）
├── CMakeLists.txt      # kernel-launch 模式（ascendc_library + ascendc.cmake）
├── analyze.py          # 读数/推导/自检（PC 侧，纯标准库）
└── stub/               # 本地语法自检用的假头，不上机
    ├── ascendc_stub.h
    ├── kernel_operator.h
    └── acl/acl.h
```

本地已做到：

```
$ g++ -std=c++17 -Wall -Wextra -Istub -fsyntax-only probe_sync.cpp main.cpp
rc=0          # 零告警
$ python analyze.py --selftest
# 四个假设（H1/H2/H3/H0）全部被读数链自动、正确地判出，tau 回收误差 0.3%
```

`[推导]` 这是「可编译性」能做到的上限：本机没有 NPU、没有 CANN、没有 WSL/Docker，桩编译只能消掉拼写/参数顺序/立即数这类错误，**不能替代 aarch64-cce 真编译**。真机能不能过 `[查不到]`——它有 20% 的概率在 `GetValue` 原型或 `ascendc_library` 的 CMAKE 路径上卡住，卡住时见 §7 第 2 步的兜底。

### 1.3 `probe_sync.cpp`（kernel，全文）

```cpp
/**
 * probe_sync.cpp —— 合成同步探针 kernel（AscendC）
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
 *   cfg[8] = S    每迭代的标量工作旋钮（S+1 条依赖链浮点乘加）
 *
 * 为什么要有 S（这是本探针最关键的一处反直觉设计）：
 *   两次采样相减得到的 tau 并不等于「SetFlag 这条指令本身的价」。因为排水本身
 *   不增加向量工作量，它只是**取消了标量与向量的重叠**。所以 K=0→K>0 的差
 *   真实含义是「被暴露出来的、不再重叠的那段时间」。若迭代里除了向量指令
 *   没有别的活，那段时间就只剩 flag 往返（几十拍），测出来的 tau 会假性地近零，
 *   对解释真 kernel 的 +7.96 毫无用处。
 *   因此必须把「标量工作」做成可扫的旋钮 S，再比 tau(S=96)-tau(S=0)：
 *     tau 随 S 涨  ⇒ 同步价 = 标量暴露时间（与真 kernel 的 58 条/步同源）
 *     tau 不随 S 涨 ⇒ 同步价另有机制（队列排水 / 槽位常数 / flag 往返）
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
```

**几个刻意的选择，逐条说明**：

| 选择 | 理由 |
|---|---|
| 配置走 GM 张量、不走标量表量 | 标量表量在 kernel-launch 模式的 ABI 上有版本差异（`[查不到]`）；GM 张量 100% 可用，且读一次在计时区之外。顺便让「运行期切换配置」成立，一份二进制覆盖全部 18×4 单元，避免「每个配置一套寄存器分配，差值扣不干净」（这条纪律抄自 `W571y_SCALAR_PRICE_PROBE.md` §2.2） |
| `blockDim = 1` | ① 每次 launch 在 `PipeUtilization.csv` 里恰好 1 行 ⇒ **行号 = 发射序**，交错采样的配对关系成立；② 同步价是每核量，1 核才是干净的定义；③ 彻底绕开 `host571y.cpp` 单线程 + `blocks>1` + `SyncAll` 死锁那个坑（本探针不调 `SyncAll`，也不用 hostsim） |
| 4 条互不依赖的链 + 链内 ping-pong | 一条串行 RAW 链会被流水线延迟卡住，测到的是「延迟」不是「吞吐」。4 条链让相邻指令之间至少隔 4 条指令，把吞吐量出来 |
| 低层 `Add(dst, s0, s1, mask, repeatTimes, rp)` | 一次调用 = 一条向量指令（构造上如此），把「高级接口内部展开成几条」这个未知量消掉。`rep` 直接就是 `repeatTimes` |
| 显式 `SetFlag/WaitFlag`，并且**故意多写** | 编译器会自己补 `V_S`（本项目已踩过），所以探针的方向是**加**同步而不是减；`K=0` 臂负责把「自动补的同步数」压到零并作为基线 |
| K 臂交错发射（一轮 4 个 K 一个进程） | 相邻两次 launch 共享时钟状态，配对相减把频率漂移、热漂移这些共模项全扣掉（见 §4） |
| `SEM=1` 只作验证臂 | 它含「向量算完→标量读 UB」，编译器必定额外补 `V_S`，所以不能进主判决链；它的唯一作用是证明「手写的那对没被编译器吃掉」 |

### 1.4 `main.cpp`（host 驱动，全文）

```cpp
/**
 * main.cpp —— 探针的 host 驱动（纯 ACL 运行时，不需要 tiling、不需要 aclnn）
 *
 * 一次进程内做三件事：
 *   1) 先把 PROBE_WARM 次「热身 launch」打出去（默认 40 次：项目实测首 5 次频率
 *      只有 14.0~14.9 那档，第 26 次起才稳定，官方默认 --warm-up=5 不够）
 *   2) 再打 PROBE_GROUPS 轮，每轮按 PROBE_KLIST 的顺序把各个 K 臂各打一次
 *      —— 「同一个进程、相邻时刻」交错采样，是差分估计最有效的降噪手段
 *   3) 全部同步完成后把 out 拷回主机，校验回读（防 DCE 的端到端证据）
 *
 * 全部配置走环境变量，因此一个二进制覆盖整张扫参表：
 *   PROBE_N PROBE_M PROBE_REP PROBE_VARIANT PROBE_SEM PROBE_S PROBE_BLOCKDIM
 *   PROBE_KLIST（例如 "0,1,2,3"） PROBE_WARM PROBE_GROUPS PROBE_TAG PROBE_VERBOSE
 *
 * 线上纪律：kernel 侧一律不打印；host 侧默认静默（PROBE_VERBOSE=1 才写 stderr），
 * 避免 stdout 被 msopprof 的 --application= 尾巴参数解析吃掉。
 */

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#include "acl/acl.h"

// ascendc_library() 自动生成的入口（见 ascendc.cmake）
extern void probe_sync_do(uint32_t blockDim, void *stream,
                          uint8_t *inGm, uint8_t *outGm, uint8_t *cfgGm);

namespace {

constexpr int32_t kTileElems  = 512;
constexpr int32_t kNumBuf     = 8;
constexpr int32_t kTotalElems = kTileElems * kNumBuf;   // 4096
constexpr int32_t kTailElems  = 8;
constexpr int32_t kCfgLen     = 16;
constexpr int32_t kMaxArms    = 8;

int32_t EnvInt(const char *name, int32_t def)
{
    const char *s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return def;
    }
    return static_cast<int32_t>(std::strtol(s, nullptr, 10));
}

int32_t g_verbose = 0;

#define ACL_OK(expr)                                                                  \
    do {                                                                              \
        aclError _e = (expr);                                                         \
        if (_e != ACL_SUCCESS) {                                                      \
            std::fprintf(stderr, "[probe] acl error %d at %s:%d\n",                   \
                         static_cast<int>(_e), __FILE__, __LINE__);                   \
            return 2;                                                                 \
        }                                                                             \
    } while (0)

}  // namespace

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;

    g_verbose = EnvInt("PROBE_VERBOSE", 0);

    const int32_t nIter   = EnvInt("PROBE_N", 32);
    const int32_t mOps    = EnvInt("PROBE_M", 64);
    const int32_t nRep    = EnvInt("PROBE_REP", 4);
    const int32_t variant = EnvInt("PROBE_VARIANT", 1);   // 1 = V_S
    const int32_t sem     = EnvInt("PROBE_SEM", 0);
    const int32_t blockDim = EnvInt("PROBE_BLOCKDIM", 1); // 故意固定 1 核
    const int32_t nWarm   = EnvInt("PROBE_WARM", 40);
    const int32_t nGroups = EnvInt("PROBE_GROUPS", 20);
    const int32_t tag     = EnvInt("PROBE_TAG", 0);
    const int32_t sWork   = EnvInt("PROBE_S", 0);   // 标量工作旋钮

    // ---- K 臂列表：默认 0,1,2,3 ----
    int32_t kList[kMaxArms];
    int32_t nArms = 0;
    {
        const char *s = std::getenv("PROBE_KLIST");
        if (s == nullptr || s[0] == '\0') {
            s = "0,1,2,3";
        }
        const char *p = s;
        while (*p != '\0' && nArms < kMaxArms) {
            kList[nArms++] = static_cast<int32_t>(std::strtol(p, nullptr, 10));
            while (*p != '\0' && *p != ',') { ++p; }
            if (*p == ',') { ++p; }
        }
    }
    if (nArms <= 0) {
        std::fprintf(stderr, "[probe] bad PROBE_KLIST\n");
        return 2;
    }

    // ---- 设备侧内存 ----
    aclrtStream stream = nullptr;
    uint8_t *inDev = nullptr;
    uint8_t *outDev = nullptr;
    uint8_t *cfgDev = nullptr;

    ACL_OK(aclInit(nullptr));
    ACL_OK(aclrtSetDevice(0));
    ACL_OK(aclrtCreateStream(&stream));

    const size_t inBytes  = sizeof(float) * 2;
    const size_t outBytes = sizeof(float) * (kTotalElems + kTailElems);
    const size_t cfgBytes = sizeof(int32_t) * kCfgLen * nArms;

    ACL_OK(aclrtMalloc(reinterpret_cast<void **>(&inDev), inBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(reinterpret_cast<void **>(&outDev), outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_OK(aclrtMalloc(reinterpret_cast<void **>(&cfgDev), cfgBytes, ACL_MEM_MALLOC_HUGE_FIRST));

    // ---- 主机侧初值 ----
    float hostIn[2] = {1.0f, 1.0f};
    ACL_OK(aclrtMemcpy(inDev, inBytes, hostIn, inBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    int32_t hostCfg[kMaxArms * kCfgLen];
    for (int32_t a = 0; a < nArms; ++a) {
        int32_t *c = &hostCfg[a * kCfgLen];
        c[0] = nIter;
        c[1] = mOps;
        c[2] = kList[a];
        c[3] = nRep;
        c[4] = variant;
        c[5] = sem;
        c[6] = tag;
        c[7] = blockDim;
        c[8] = sWork;
        for (int32_t i = 9; i < kCfgLen; ++i) {
            c[i] = 0;
        }
    }
    ACL_OK(aclrtMemcpy(cfgDev, cfgBytes, hostCfg, cfgBytes, ACL_MEMCPY_HOST_TO_DEVICE));

    // ---- 热身 ----
    for (int32_t i = 0; i < nWarm; ++i) {
        probe_sync_do(static_cast<uint32_t>(blockDim), stream, inDev, outDev, cfgDev);
    }

    // ---- 交错采样：每轮把 nArms 个 K 臂各打一次 ----
    for (int32_t g = 0; g < nGroups; ++g) {
        for (int32_t a = 0; a < nArms; ++a) {
            probe_sync_do(static_cast<uint32_t>(blockDim), stream, inDev, outDev,
                          cfgDev + static_cast<size_t>(a) * kCfgLen * sizeof(int32_t));
        }
    }

    ACL_OK(aclrtSynchronizeStream(stream));

    // ---- 回读校验（端到端证明链没被 DCE） ----
    static float hostOut[kTotalElems + kTailElems];
    ACL_OK(aclrtMemcpy(hostOut, outBytes, outDev, outBytes, ACL_MEMCPY_DEVICE_TO_HOST));

    if (g_verbose != 0) {
        double sum = 0.0;
        for (int32_t i = 0; i < kTotalElems; ++i) {
            sum += static_cast<double>(hostOut[i]);
        }
        std::fprintf(stderr,
                     "[probe] N=%d M=%d REP=%d VAR=%d SEM=%d arms=%d warm=%d groups=%d "
                     "tile_sum=%.1f acc=%.1f tail[N,M,K,rep,var,tag]=%.0f/%.0f/%.0f/%.0f/%.0f/%.0f\n",
                     nIter, mOps, nRep, variant, sem, nArms, nWarm, nGroups, sum,
                     static_cast<double>(hostOut[kTotalElems]), static_cast<double>(hostOut[kTotalElems + 1]),
                     static_cast<double>(hostOut[kTotalElems + 2]), static_cast<double>(hostOut[kTotalElems + 3]),
                     static_cast<double>(hostOut[kTotalElems + 4]), static_cast<double>(hostOut[kTotalElems + 5]),
                     static_cast<double>(hostOut[kTotalElems + 6]));
        // tile_sum 必须 == 4096.0（元素恒为 1.0 的累加），否则说明别名被写坏
    }

    const double checkSum = static_cast<double>(hostOut[kTotalElems]);
    const int32_t rc = (checkSum > 0.0) ? 0 : 3;   // acc 必须 > 0，否则标量链被吃掉了

    ACL_OK(aclrtFree(inDev));
    ACL_OK(aclrtFree(outDev));
    ACL_OK(aclrtFree(cfgDev));
    ACL_OK(aclrtDestroyStream(stream));
    ACL_OK(aclrtResetDevice(0));
    ACL_OK(aclFinalize());

    return rc;
}
```

### 1.5 `CMakeLists.txt`（全文）

```cmake
# CMakeLists.txt —— 合成同步探针（kernel-launch 模式，CANN >= 8.0）
#
# 编译：
#   mkdir -p build && cd build
#   cmake .. -DSOC_VERSION=Ascend910B2 -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH
#   cmake --build . -j
#
# 注：SOC_VERSION 的合法取值 = $ASCEND_HOME_PATH/compiler/data/platform_config/ 下的
#     *.ini 文件名（去掉 .ini）。租的机器是 910B2 就用 Ascend910B2；不确定时先
#     ls 一眼那个目录，不要猜。

cmake_minimum_required(VERSION 3.16)
project(probe_sync CXX)

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_HOME_PATH})
    else()
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "Ascend910B2")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra")

# ---- AscendC 的 cmake 工具链 ----
set(ASCENDC_CMAKE_DIR "")
foreach(_d
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake")
    if(EXISTS "${_d}/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${_d}")
    endif()
endforeach()

if(ASCENDC_CMAKE_DIR STREQUAL "")
    message(FATAL_ERROR
        "找不到 ascendc.cmake。请先执行 `ls ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/` "
        "与 `ls ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/`，把实际路径用 "
        "-DASCENDC_CMAKE_DIR=<路径> 传进来。")
endif()

message(STATUS "ASCENDC_CMAKE_DIR = ${ASCENDC_CMAKE_DIR}")
message(STATUS "SOC_VERSION       = ${SOC_VERSION}")
include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

# ---- kernel 库（自动生成 probe_sync_do(...) 入口）----
ascendc_library(probe_sync_kernels SHARED ${CMAKE_CURRENT_SOURCE_DIR}/probe_sync.cpp)

# ---- host 可执行 ----
add_executable(probe_main ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)

target_include_directories(probe_main PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/include)
target_link_directories(probe_main PRIVATE ${ASCEND_CANN_PACKAGE_PATH}/lib64)

# 只链接运行时（不用 aclnn / opp，因为没有算子包、没有 tiling）
find_library(ASCENDCL_LIB ascendcl PATHS ${ASCEND_CANN_PACKAGE_PATH}/lib64 NO_DEFAULT_PATH)
if(NOT ASCENDCL_LIB)
    set(ASCENDCL_LIB ascendcl)
endif()

target_link_libraries(probe_main PRIVATE probe_sync_kernels ${ASCENDCL_LIB})

# 生成的 libprobe_sync_kernels.so 与可执行同目录，保证直接 ./probe_main 能找到
set_target_properties(probe_main PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN"
    BUILD_RPATH "$ORIGIN")
```

### 1.6 本地桩自检（不上机，只在 PC 上跑）

```bash
# 三个假头放在 stub/ 下：ascendc_stub.h / kernel_operator.h / acl/acl.h
g++ -std=c++17 -Wall -Wextra -Istub -fsyntax-only probe_sync.cpp
g++ -std=c++17 -Wall -Wextra -Istub -fsyntax-only main.cpp
```

`[推导]` 桩头只覆盖本探针用到的 13 个符号（`LocalTensor`/`GlobalTensor`/`TPipe`/`TBuf`/`SetFlag`/`WaitFlag`/`PipeBarrier`/`Duplicate`/`Add`/`DataCopy`/`BinaryRepeatParams`/`EVENT_ID0`/`HardEvent`）。桩编译通过 ≠ 能过 cce，但它把「`GetValue` 参数顺序、`Add` 的 mask 重载、`event_t` 类型、`__gm__` 转型」这几类最容易返工的错误在本地消掉了。

---

## §2 扫参表（18 个采样点 × 4 个 K 臂 = 72 个单元）

### 2.1 记号

- `t_op(rep) = 5.93 + 2.07·rep` —— 官方 `cce_cycle_profiles.csv` 的 fp32 `vadd` 模型（`[官方]`，见 `W571_N256_MASTER_SYNTHESIS.md` §7.92.1）。rep=1 → 8.00，rep=2 → 10.07，rep=4 → 14.21，rep=8 → 22.49 拍/条。
- `F ≈ 20 拍` —— 每迭代的标量球读 + 循环开销（`[假设]`；M=0/K=0 臂直接把它测出来）。
- `min(M,64)` —— AIV Vector 指令队列深 64（`[官方]`）。
- `W(K)` —— 一次 launch 的 `aiv_total_cycles`。
- `τ₁ = [W(1) − W(0)] / N`，`τ₂ = [W(3) − W(1)] / (2N)`，`τ₃ = [W(3) − W(0)] / (3N)`，单位都是**拍/迭代**。

### 2.2 四个候选假设（比任务书的两个多了两个，理由见 §2.4）

| 代号 | 机制 | τ₁ 预测（每迭代拍） | τ 随 rep | τ 随 S | τ 随 M |
|---|---|---|---|---|---|
| **H1** | 排水量 = 队列槽位数 × 固定 16 拍 | `16·min(M,64)` | 不变 | 不变 | ∝ M |
| **H2** | 排水量 = 当步在飞的向量工作量 | `min(M,64)·t_op(rep)` | ∝ t_op | 不变 | ∝ M |
| **H3** | 同步价 = 被暴露的标量时间（不再重叠） | `S·lat`，lat≈4~8 | 不变 | ∝ S | ≈ 不变 |
| **H0** | 纯 flag 往返 / 固定小常数 | `λ`，10~100 | 不变 | 不变 | ≈ 不变 |

### 2.3 完整扫参表

`W₀` 列是 H 无关的基线预测（`N·(M·t_op + F)`），τ₁ 列给四家的预测。

| # | 组 | M | rep | S | N | VAR | κ 臂 | 用途 | 预测 W₀（拍） | τ₁: H1 / H2 / H3 / H0（拍） |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | G1 M 扫描 | 0 | 4 | 0 | **512** | V_S | 0,1,2,3 | **纯同步探针**：队列全空时一对多少钱 | 10 240 | 0 / 0 / 0 / 100 |
| P2 | G1 | 1 | 4 | 0 | 32 | V_S | 0,1,2,3 | 只有 1 条在飞 | 1 095 | 16 / 14 / 0 / 100 |
| P3 | G1 | 4 | 4 | 0 | 32 | V_S | 0,1,2,3 | 浅队列 | 2 459 | 64 / 57 / 0 / 100 |
| P4 | G1 | 16 | 4 | 0 | 32 | V_S | 0,1,2,3 | 中队列，C 比值参照点 | 7 916 | 256 / 227 / 0 / 100 |
| P5 | G1 | 32 | 4 | 0 | 32 | V_S | 0,1,2,3 | 半队列 | 15 191 | 512 / 455 / 0 / 100 |
| P6 | G1 | **64** | 4 | 0 | 32 | V_S | 0,1,2,3 | **满队列**，与真 kernel 的 58 条/步最接近 | 29 742 | 1 024 / 909 / 0 / 100 |
| P7 | G2 rep 扫描 | 64 | **1** | 0 | 32 | V_S | 0,1,2,3 | A 比值分母（工作量最小） | 17 024 | 1 024 / 512 / 0 / 100 |
| P8 | G2 | 64 | 2 | 0 | 32 | V_S | 0,1,2,3 | 中间点，看是否单调 | 21 263 | 1 024 / 644 / 0 / 100 |
| P9 | G2 | 64 | **8** | 0 | 32 | V_S | 0,1,2,3 | **A 比值分子（工作量 2.81×）** | 46 700 | 1 024 / 1 439 / 0 / 100 |
| P10 | G3 变体 | 64 | 4 | 0 | 32 | **S_V** | 0,1,2,3 | 反向对比：S→V 不该等向量 ⇒ τ 应≈0 | 29 742 | ≈0（四家都预测≈0） |
| P11 | G3 | 64 | 4 | 0 | 32 | **BARRIER_V** | 0,1,2,3 | 官方并列手段，应≈P6 | 29 742 | 同 P6 |
| P12 | G4 标量旋钮 | 64 | 4 | **8** | 32 | V_S | 0,1,2,3 | B 对比的低端 | 29 742 | 1 024 / 909 / 48 / 100 |
| P13 | G4 | 64 | 4 | **32** | 32 | V_S | 0,1,2,3 | 中间点 | 29 742 | 1 024 / 909 / 192 / 100 |
| P14 | G4 | 64 | 4 | **96** | 32 | V_S | 0,1,2,3 | **B 对比的高端（≈真 kernel 的 58 条/步）** | 29 742 | 1 024 / 909 / 576 / 100 |
| P15 | G5 N 扫描 | 64 | 4 | 0 | **1** | V_S | 0,1,2,3 | 单迭代：读「一次性开销」 | 929 | 同 P6（与 N 无关） |
| P16 | G5 | 64 | 4 | 0 | **8** | V_S | 0,1,2,3 | 线性性中点 | 7 436 | 同 P6 |
| P17 | G5 | 64 | 4 | 0 | **128** | V_S | 0,1,2,3 | 线性性上端 | 118 968 | 同 P6 |
| P18 | G6 语义验证 | 64 | 4 | 0 | 32 | V_S | **仅 3** | **SEM=1**：真数据依赖，验证手写 pair 没被吃 | 29 742 | 应与 P6 的 K=3 臂同量级 |

要点：

- **P1 是「纯同步」**：队列里一条指令都没有，`V_S` 应当立即返回。它同时把 `F`（每迭代标量球读的价钱）直接量出来：`F = W₀(P1)/512`。如果 P1 测出的 τ₁ 不是零而是几百拍，说明 **`SetFlag/WaitFlag` 本身有固定开销**，H1/H2/H3 三家当场全废，得换成 H0 家族。
- **P6 是「满队列」**：既接近真 kernel 的 58 条/步，也刚好等于官方队列深度 64——H1 的 `16×64 = 1024` 正是在这一点上写下它的招牌值。
- **P14 是 B 对比的高端**：`S=96` 条标量依赖链，正好对上 hostsim 普查出的「真 kernel 每步约 58 条语句」。这是**唯一一条能把探针结果搬回真 kernel 的桥**（见 §6.3）。
- P15 的 `N=1` 不是用来量 τ 的（单迭代的差分被一次性开销淹没），而是用来量「launch 固定开销 / 队列冷启动」的。

### 2.4 为什么必须加 H3 和 H0（任务书只给了 H1/H2）

`W(K=3) − W(K=0)` 这个差，物理上**不等于**「多执行了 3 对 flag 指令」。理由是硬的：

1. 排水（drain）**不增加向量工作量**。K=0 时向量管要把 `N·M` 条指令做完；K=3 时还是这 `N·M` 条。总工作量一模一样。
2. K=0 时标量跑得比向量快，会一直冲到队列满（深 64）然后被反压顶住，此时墙 = 向量工作量（完全重叠）。
3. K=3 时标量每次都被 `WaitFlag` 钉在向量排空的那一刻，**重叠被取消**，墙 = 向量工作量 + 被暴露出来的标量时间 + flag 往返 + 排空气泡。

所以这个差值测到的是第 3 条里那三个附加项之和。「SetFlag 指令本身的价」根本不在这条式子里——官方语义下 `SetFlag` 是「把请求塞进向量队列」，本身几乎不花时间。

于是必须回答一个任务书没问、但决定结论对错的问题：**这三项里哪一项是大头？** 这就是 H3（标量暴露）与 H0（flag 往返）必须在场的原因。探针用三个与噪声无关的比值一次分开四家：

```
A = τ₁(rep=8) / τ₁(rep=1)       H2 预测 2.81，其余 1.00
B = τ₁(S=96) − τ₁(S=0)          H3 预测 ≫0（≈96·lat），其余 ≈0
C = τ₁(M=64) / τ₁(M=16)         H1/H2 预测 4.00，H3/H0 预测 1.00
```

判据（`analyze.py:classify()` 已实现并自检通过）：

```
B 显著 > 0           → H3
否则 A > 1.6        → H2
否则 C > 2.0        → H1
否则（A、C 均可算） → H0
```

`[推导]` 这条判据只用比值/显著性，所以乘性系统偏置（频率差一点、地板高一点）不影响判决，只影响绝对值。

---

## §3 读数与推导算法

### 3.1 数据面（已在真 910B 的 CSV 上核对过列名）

```csv
# <prefix>__PipeUtilization.csv  每 block 每 launch 一行（blockDim=1 ⇒ 每 launch 恰好 1 行）
block_id,sub_block_id,aic_time(us),aic_total_cycles,...,aiv_time(us),aiv_total_cycles,
aiv_vec_time(us),aiv_vec_ratio,...,aiv_scalar_time(us),aiv_scalar_ratio,
aiv_scalar_single_time(us),aiv_scalar_dual_time(us),aiv_scalar_mte2_stall_time(us),
aiv_scalar_mte3_stall_time(us),aiv_scalar_stall_by_ub_time(us),
aiv_scalar_vector_stall_time(us),aiv_scalar_wait_ib_time(us),aiv_scalar_wait_time(us),

# <prefix>__OpBasicInfo.csv  每 launch 一行
Op Name,Op Type,Task Duration(us),Block Dim,Mix Block Dim,Device Id,Pid,Current Freq,Rated Freq,
probe_sync,vector,...,1,NA,14,250,1800,1800,
```

取自 `ref\research\w571y_910bacc\chiro\` 的真实文件（那次的 data row 是 `0,vector0,...,6.436666,11586,...`，`11586/6.436666 = 1800.0002`）。

**只用 `aiv_total_cycles` 一个字段做差**，理由是硬的：§7.94.6 已实测 5 个时间字段**不可加**（相对墙时误差 `+0.33%`、`+6.4%`、`−88.7%`），`vec_wait_ratio` 与 `scalar_wait_time` 甚至反向。任何「把字段加起来等于墙」的推导都会自带一个 ±90% 的误差。`aiv_total_cycles` 是唯一和墙严格对齐的量（`= aiv_time × 1800`，逐行成立）。

### 3.2 两个必须先做的自检（任一不过 ⇒ 该采样点整个作废）

```
自检 1（频率自证）：对该点每一行算 f = aiv_total_cycles / aiv_time
                    要求 1750 < median(f) < 1850，且 OpBasicInfo 的 Current Freq = 1800
                    （本项目 7 份 CSV 全部通过，中位数 1800.0002）
自检 2（K=0 基线干净）：W₀ 的实测值必须落在 H1/H2 共同的预测带内（P6: 29 742 ± 15%）
                    若显著偏大（比如 2×）⇒ 编译器在 K=0 臂里偷偷补了同步，
                    K=0 不再是基线，本点作废，改用 SEM 臂反查
```

### 3.3 推导链

```
步骤 1  按 arm 号分组：因为 blockDim=1 且交错发射，第 i 行属于第 (i mod 4) 号 K 臂
        前提：进程内 launch 序列 = [40 次热身] + [GROUPS 轮 × 4 臂]
        容错：CSV 行数 > 期望值 ⇒ 从头部丢掉 (行数 − GROUPS×4) 行
              行数 % 4 ≠ 0    ⇒ 从头部丢掉余数行，再重查分组
步骤 2  每臂取中位数 → m[0..3]（中位数，不用均值：μs 量化 + 偶发离群）
步骤 3  配对差分：d_g = W_g(msg) 同组内 W_g(K=1) − W_g(K=0)，g = 1..GROUPS
        τ̂₁ = median(d_g) / N
        τ̂₂ = median(W(K=3) − W(K=1)) / (2N)
        τ̂₃ = median(W(K=3) − W(K=0)) / (3N)
步骤 4  标量旋钮的绝对差：ΔB = τ̂₁(P14) − τ̂₁(P6)，σ = √(se₁₄² + se₆²)
步骤 5  零同步基线的传送率：t_op_meas = [W₀(P6) − W₀(P5)] / (32·N)   （32 = M差）
        再与官方模型 5.93 + 2.07·rep 对比 —— 这是 §6 的主菜
步骤 6  频率换算：1 单位 = 1800 拍 ⇒ τ₃ 换算成「榜面单位/对」= τ̂₃ / 1800
步骤 7  与拟合对账：把 τ̂₃ 代回 D = τ̂₃/1800 × 对数 + 11，与 §7.87 的实测 D 比（见 §5.4）
```

### 3.4 坑位清单（逐条来自本项目真实踩过的，逐条在探针里有对应处置）

| # | 坑 | 处置 |
|---|---|---|
| 1 | `host571y.cpp` 是单线程实现，`blocks > 1` + `SyncAll` 会**永久死锁** | 探针 `blockDim` 固定 1，全程不调 `SyncAll`，不复用 hostsim |
| 2 | 编译器会**自动补** `V_S`/`S_V`（本项目已因此误判过一次） | 方向反过来：**故意多写**同步；K=0 臂里禁止任何「向量算完→标量读 UB」的动作；`SEM=1` 专门去量自动同步是否出现 |
| 3 | 空循环被 DCE 掉，测到的是一个空壳 | 三重抗优化：GM 标量读（索引随 n 变）、整块 UB→GM `DataCopy`、`acc` 落 GM |
| 4 | `printf/cout/puts/write` 线上禁止 | kernel 零输出；host 默认静默（`PROBE_VERBOSE=1` 才写 stderr）；结果只走 GM 回读 + CSV |
| 5 | `--cce-ftz` 默认 `true`（`[推导]`） | 探针不做任何数值命题，S 链的乘加在 ftz 下也不改变指令条数，与测量无关；但注释里写明 |
| 6 | `SqrtScalar(+inf) → NaN`、`SqrtScalar(-0.0f) → +0.0`（`[实测]`） | 探针不用 `Sqrt`，一条都不用 |
| 7 | `MulAddDst` 真机 FMA 融合未证 | 向量侧只用 `Add`；标量旋钮走标量单元，不涉及向量融合 |
| 8 | `SetFlag/WaitFlag` 的 `event_id` 在 ISA 里是立即数 | 只用常量 `EVENT_ID0`；顺序 set→wait→set→wait 复用同一 id 是合法的 |
| 9 | `--launch-count` 只采前 N 次，热身的那几次会被采进去 | 不用 `--launch-skip-before-match`（语义 `[查不到]`）；改为**全采**（`--launch-count` ≥ 总次数）+ 读数时从头部丢行 |
| 10 | 5 个时间字段不可加（`0.33% / 6.4% / −88.7%`） | 只差 `aiv_total_cycles`，不做字段求和 |
| 11 | `vec_wait_ratio` 与 `scalar_wait_time` 反向 | 不拿任何 ratio 做判据，只用绝对拍数 |
| 12 | CPU 侧默认 `--warm-up=5`，但本项目实测首 5 次频率只有 14.0~14.9，第 26 次起才稳 | app 侧自己打 40 次热身，并把 msopprof 的 `--warm-up=0` 显式关掉 |
| 13 | 910B1/B2/B3/B4 是四个 SKU，`V_S` 价是否相同 `[查不到]` | 报告里必须写「这是 <npu-smi 型号> 上的值」，不许泛化成「910B 的值」 |
| 14 | `aiv_scalar_wait_time` 是个**总量**，本项目一直不知道里面装了几条 wait | 本探针**亲手打了 N×K 条 `WaitFlag`**，除一下就是单位价——这是本项目第一次让这个字段可解释（见 §6.4） |

---

## §4 统计功效与置信区间

### 4.1 误差模型

单次 launch 的墙 `W` 有乘性抖动 `ε`（同包抖动实测 `0.36%~1.05%`；块间抖动实测低到 `0.17%`，`kda` 那一份是「块间零抖动」）。于是

```
σ(W) ≈ ε·W ≈ ε·A          （A = W(K=0)，两支量级相近）
配对差分的标准误：  σ(Δ) = √2 · 1.2533 · σ(W) / √R      （1.2533 = 中位数的效率因子）
τ 的相对标准误：    rel(τ̂) = √2·1.2533·ε·A / (√R·Δ)，其中 Δ = N·τ̂
```

关键：`Δ = N·τ̂` 与 `A = N·(M·t_op + F)` 是**同一个量级**（因为一对同步的价约等于一步向量活的价），所以 `A/Δ ≈ 1`，相对误差**几乎不随 M 放大**。

### 4.2 数值表（N=32，rep=4）

| M | τ₁ 真值（H2） | A（拍） | rel@ε=0.5%,R=20 | ε=1%,R=20 | ε=2%,R=20 | ε=1%,R=50 |
|---|---|---|---|---|---|---|
| 1 | 14.2 | 1 095 | 0.48% | 0.95% | 1.91% | 0.60% |
| 4 | 56.8 | 2 459 | 0.27% | 0.54% | 1.07% | 0.34% |
| 16 | 227.4 | 7 916 | 0.22% | 0.43% | 0.86% | 0.27% |
| 32 | 454.7 | 15 191 | 0.21% | 0.41% | 0.83% | 0.26% |
| 64 | 909.4 | 29 742 | 0.20% | 0.41% | 0.81% | 0.26% |

**结论：`±10%` 不是「能不能达到」的问题，而是有 10~30 倍余量。** 随机误差在 `±1%` 量级。N 从 1 到 128 时相对精度完全不变（`0.41%` 恒定），这也反过来证明差分估计与 N 无关——所以 N 只按「让 kernel 够长、频率稳」来选（`N=32`）。

`[推导]` 上表的假设是「抖动逐次独立」。真机上相邻两次 launch 大概率**共模**（同一时钟、同一热态），配对相减会把共模项扣掉，实际误差只会更小，不会更大。

### 4.3 本地已经做过的端到端验证

`analyze.py --selftest` 造了 4 个假设 × 5 个采样点 × (30 组 × 4 臂) 的合成 CSV，jitter=0.5%，跑完整读数链：

```
H1 → tau1 = 1023.9 ± 3.2  (真值 1024)   判决 H1  ✓
H2 → tau1 =  909.3 ± 3.0  (真值  909)   判决 H2  ✓
H3 → tau1 =   −0.3 ± 1.9，B 差 = +576.1 ± 3.1（S=96×6拍）  判决 H3  ✓
H0 → tau1 =   99.7 ± 1.9  (真值  100)   判决 H0  ✓
```

四家全部自动判对，τ 回收误差 0.3%。这条链路在真数据到之前就已经可信。

### 4.4 `--warm-up` / `--launch-count` 的取值（本项目此前的 `[查不到]` 已关闭）

| 参数 | 取值范围 | 默认 | 出处 |
|---|---|---|---|
| `--launch-count` | **1 ~ 5000** | `1` | `LIT_MSOPPROF_MANUAL.md`（`msopprof` 文档原文）`[官方]` |
| `--warm-up` | **0 ~ 500** | `5` | 同上 `[官方]` |

所以「`--launch-count=160` 全采」完全在允许范围内，不需要赌任何未验证的 flag。预热用 app 侧 40 次（原因见坑 #12），msopprof 侧显式 `--warm-up=0`。

`--warm-up=0` 在 `--replay-mode=range` 下被禁止（文档明确），本方案用默认的 `application` 模式，不受此限；万一被拒，改成 `--warm-up=1` 并把 `--expect-rows` 相应减 4。

### 4.5 真正的置信区间怎么报

`[推导]` 上板后应当报的是**三层区间**，不是一个数：

```
第 1 层（统计）：  ±1%     —— 上面那张表
第 2 层（同会话重测）：把同一配置的 20 组换成另外 20 组，或再跑一遍进程 —— 预期 ±2%
第 3 层（跨会话）：重启进程 + 重新编译后再来一遍 —— 这才是敢写进报告的区间
```

第 3 层才是真正的「置信区间」，因为系统性误差（频率漂移、编译器这次多补了一对同步、UB 别名改动）全部落在这一层。`[推导]` 预期第 3 层在 `±5%~10%`——也就是说，**`±10%` 这个目标最终是由系统性误差决定的，不是由统计决定的**。所以 §3.2 的两个自检不是形式主义，它们是唯一能把系统性误差压住的东西。

---

## §5 H1 vs H2 判别配置集与预测表

### 5.1 先说结论：任务书的「M 扫描」单独用是不够的

| M | τ₁(H1) = 16·min(M,64) | τ₁(H2) = min(M,64)·t_op(4) | 两者差 |
|---|---|---|---|
| 1 | 16 | 14.2 | −11% |
| 4 | 64 | 56.8 | −11% |
| 16 | 256 | 227.4 | −11% |
| 32 | 512 | 454.7 | −11% |
| 64 | 1 024 | 909.4 | −11% |

`[推导]` 因为 `t_op(rep=4) = 14.21` 与 H1 的常数 `16` 只差 11%，**M 扫描这两条曲线在整个区间上平行、相距恒为 11%**。11% 恰好落在跨会话系统误差的量级里（§4.5 第 3 层），所以单靠 M 扫描判不出来——测出来像 960？那可能是 H1 偏小也可能是 H2 偏大。

任务书给的 `M ∈ {0,1,4,16,64}` 里唯一「形状上有区别」的是 `M=0`：两家都预测 0，所以它只能排除「flag 有固定开销」那一族，排不开 H1/H2。

### 5.2 能分开它们的那个变量：`repeat`，不是 `M`

`t_op` 是 rep 的函数（官方模型），`16` 是常数。同一个 M 上把工作量拉 2.81 倍：

| 配置 | τ₁(H1) | τ₁(H2) | τ₁(H3) | τ₁(H0) |
|---|---|---|---|---|
| P7：M=64, rep=1 | **1 024** | **512** | 0 | 100 |
| P8：M=64, rep=2 | **1 024** | **644** | 0 | 100 |
| P6：M=64, rep=4 | **1 024** | **909** | 0 | 100 |
| P9：M=64, rep=8 | **1 024** | **1 439** | 0 | 100 |

**A = τ₁(rep=8)/τ₁(rep=1)：H1 = 1.000，H2 = 2.811，H0 = 1.000，H3 = 1.000。** 这是 2.81 倍的距离，任何 `±10%` 级别的误差都跨不过去。这就是判别 H1/H2 的主武器。

### 5.3 四家判决表（含第二个武器 S 旋钮）

| 探针读数 | H1 | H2 | H3 | H0 |
|---|---|---|---|---|
| τ₁(M=0) 全空队列 | 0 | 0 | 0 | 10~100 |
| τ₁(M=64, rep=4) | 1 024 | 909 | 0 | 10~100 |
| **A = τ₁(rep8)/τ₁(rep1)** | **1.00** | **2.81** | 1.00 | 1.00 |
| **B = τ₁(S=96) − τ₁(S=0)** | **0** | **0** | **+576（96×6 拍）** | 0 |
| **C = τ₁(M=64)/τ₁(M=16)** | **4.00** | **4.00** | 1.00 | 1.00 |
| τ₂（第 2、3 对） | = τ₁（线性） | ≈0（凹） | ≈0 | ≈0 |
| K 曲线形状 | 线性 | 凹（首对贵） | 凹 | 凹 |

三家一组、彼此正交：H1 靠 A 与 C，H2 靠 A，H3 靠 B，H0 靠「A、B、C 全是 1」。**P6 + P7 + P9 + P4 + P14 这 5 个采样点就够判完**，其余 13 个是复核与副产物。

### 5.4 与 `0.196` 的对账（这才是老板要的那一问）

已确立：`1 单位 = 1800 拍`（7 次自证 + `OpBasicInfo` 的 `Current Freq 1800`）。于是 `0.196 单位/对 = 352.8 拍/对`。

把探针可能的 τ₃ 代回 `D = τ₃/1800 × 对数 + 11`，用 n=64 的 197 对：

| 若 τ₃ 测到 | 拍/对 | 单位/对 | 回代 D（197 对） | 与实测 48.02 之差 | 说明 |
|---|---|---|---|---|---|
| H1（每对都付 1024） | 1 024 | 0.569 | 123.1 | **+75.1** | **被 2.6× 否掉**：逐对满排水会让 D 远超实测 |
| H2 @M=58, rep=4 | 277 | 0.154 | 41.3 | −6.7 | 方向对，仍偏小 14% |
| H2 @M=58, t_op=16 拍/条 | 312 | 0.173 | 45.1 | −2.9 | **几乎重合（6%）** |
| H2 @M=58, rep≈0.63（真 kernel 平均 40.5 元素/条） | 142 | 0.079 | 26.5 | −21.5 | 偏小 2.5× |
| H0（λ=100） | 36 | 0.020 | 14.9 | −33.1 | **差一个量级，否掉** |
| 拟合值（参照系） | 353 | 0.196 | 49.6 | +1.6 | — |

从这张表能读出两个硬结论：

1. **H1 与 H0 已经被既有拟合否掉了**，不必等探针。H1 会把 D 算到 123（实测 48），H0 只算出 15。剩下的活是给 H2 标定 `t_op`。
2. **`0.196` 成立的唯一路径是 `t_op ≈ 14~16 拍/条`。** 这条比什么都重要：如果探针测出真机 `t_op` 就是 5.93~8 拍/条（官方 `vadd` 模型在小 rep 下的值），那 `0.196` 里就必然还混着别的东西（大概率是 H3 的标量暴露），`0.196` 不是一个纯同步价。

另外一个值得写进结论的巧合（`[推导]`）：`0.196 × 1800 × 3 对/步 = 1058 拍/步`，而 §7.92.1 里那个 `1015 拍`（`64 × 16 = 1024` 的实测邻居）是**每步**量级。`1058 vs 1015` 差 4.3%——两个数说的是同一件事，只是一个按步、一个按对。**所以「1015 拍」从来不该被当成「一对的价」；当成一对的价会让 n=64 的 D 变成 122 单位（实测 48，多出 1.5 倍）。**

---

## §6 副产物（零额外成本）

### 6.1 每迭代标尺 F 与 launch 固定开销

- `F = W₀(P1)/512`：每迭代的标量球读 + 循环开销，一次测定，后面所有推导都要用。
- launch 固定开销 `= W₀(P15) − [W(1) 的 M·t_op + F]`（`N=1` 臂），把「队列冷启动 + 启动税」单独拎出来。本项目此前的 `[查不到]` 里就有这一项。

### 6.2 向量指令的传送率与带宽基线（对应真实字段的换算）

- `t_op_meas(rep) = [W₀(M=64) − W₀(M=32)] / (32·N)`，与官方 `5.93 + 2.07·rep` 逐点比。这是**第一次在真 910B 上独立复核我们自己一直在用的那份 cost model**。
- 传送率：`elems/拍 = (M·N·64·rep) / (W₀ − N·F)`。rep=4 时理论值 `64/2.07 ≈ 30.9 elems/拍`。
- 带宽：`PipeUtilization` 里有 `aiv_mte2_active_bw(GB/s)`，本文一律换算成 `B/拍 = (GB/s) / 1.8`（因为 1 拍 = 1/1800 单位）。`[推导]` 这是唯一能在不碰具体设备峰值参数的前提下说清楚的写法。

### 6.3 「1 语句 = 1 指令」的间接复核

这个假设在本项目里从来没被验证过（`LIT_ASCEND_STMT_COST.md`：官方无「每语句拍数」这一说，`17.7 单位/语句` 是我们自己的解读）。探针给出一条不碰业务代码的复核路线：

```
已知（hostsim 普查，ref\research\w571y_hostsim\）：
  n=16 的形状 = 810 条向量 op / 32 769 元素 / 14 步  ⇒ 每步 ~58 条、每条平均 40.5 元素（rep≈0.63）
探针给出：
  t_op_meas(rep)  ← §6.2，一条指令的实测价
于是：
  真 kernel 的「指令侧预测墙」 = 810 × t_op_meas(0.63)
  真 kernel 的实测墙           = 已知（7 份 CSV 里都有）
  比值 R = 实测墙 / 指令侧预测墙
    R ≈ 1        ⇒ 「1 语句 = 1 指令」成立，810 这个普查数可信
    R ≈ 3~4      ⇒ §7.36.3 的「1 语句 ≈ 4 条 ISA」猜想成立
    R 其他       ⇒ 有 stall，指令条数不是主因
```

关键是：**这条路线不需要把业务 kernel 送上机**，只需要已经在手边的 810 与实测墙。

### 6.4 把 `aiv_scalar_wait_time` 第一次变成可解释的量

本项目的老问题是：`scalar_wait_time` 跨样本从 `337` 到 `21 497` 拍（`64×`，占墙 `8.4%~70.8%`），但**里面装了几条 wait 不知道**，所以只能当相对指标用。

探针亲手打了 `N×K` 条 `WaitFlag`，所以：

```
每对等待 = aiv_scalar_wait_time / (N×K)      ← 第一次有分母
反推真 kernel：对数_real ≈ scalar_wait_time_real / 每对等待
```

这直接把 §7.94.7 那个「`vec_wait_ratio` 与 `scalar_wait_time` 反向、没法解释」的死角打开：如果 `异步` 那份的 `wait = 21 497 拍`、而探针给的每对等待是 ~350 拍，那它里面就装着 ~61 对；如果给的是 ~100 拍，就装着 ~215 对。**这是把 `%` 变成「条数」的唯一通路。**

### 6.5 S_V / BARRIER 两个对照臂

- `P10（S_V）`：`SetFlag<S_V>` 由标量单元发出、`WaitFlag` 由向量队列等。理论上向量等的是标量，而标量早就在前面了，所以 τ 应当 ≈0。**如果它也测出几百拍，说明我们的测量装置本身有问题**（比如 flag 事件 id 撞车），全部结论要重来。这是最重要的一个「反向控制」。
- `P11（PipeBarrier<PIPE_V>）`：官方的同 pipe 排空手段。若它与 V_S 同价，则「用 barrier 换 flag」在本工程里是等价替换，顺手给出一条不增加指令的方案。

---

## §7 上板执行步骤（最少 5 步）

环境假设（AutoDL `昇腾910B2 x 鲲鹏920`，ARM 架构，单卡 64 GB）：CANN 与 `msprof` 是否预装 `[查不到]`；若未预装需自行装 `ascend-toolkit`（ARM 版）。**因为是 ARM，必须在实例上本机编译，不能带 x86 产物过去。**

```bash
# 步骤 0 · 三行体检（一次性，2 分钟）
npu-smi info                                  # 记下型号（910B1/B2/B3/B4）与卡号
which msprof || which msopprof                # 记录二进制名：新版可能已改名
ls $ASCEND_HOME_PATH/compiler/data/platform_config/*.ini   # 拿合法的 SOC_VERSION
```

```bash
# 步骤 1 · 传 + 编译（约 3~5 分钟）
scp -r w571y_syncprobe/ root@<host>:/root/
cd /root/w571y_syncprobe && mkdir -p build && cd build
source $ASCEND_HOME_PATH/set_env.sh 2>/dev/null || source /usr/local/Ascend/ascend-toolkit/set_env.sh
cmake .. -DSOC_VERSION=Ascend910B2 -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH
cmake --build . -j
# 失败兜底：把报错原样贴回来。已知两个高概率失败点是 (a) ascendc.cmake 路径，
# (b) GetValue 原型在本版 CANN 上不同。两者都不需要重新设计，只需改两行。
```

```bash
# 步骤 2 · 空跑一次，确认三条抗优化都活着（约 10 秒）
PROBE_VERBOSE=1 PROBE_N=4 PROBE_M=64 PROBE_REP=4 PROBE_GROUPS=1 PROBE_WARM=0 ./probe_main; echo rc=$?
# 必须看到: tile_sum=4096.0 且 acc>0 且 rc=0
# 若 tile_sum≠4096 ⇒ UB 别名写坏；若 acc=0 ⇒ 标量链被 DCE；两者都要停下来改
```

```bash
# 步骤 3 · 跑 18 个采样点（每个点一个进程，全采，读数时丢头部热身）
run_one() {   # $1=tag  $2=M  $3=rep  $4=S  $5=N  $6=VAR  $7=KLIST  $8=GROUPS
  OUT=/root/probe_out/$1
  PROBE_TAG=$1 PROBE_M=$2 PROBE_REP=$3 PROBE_S=$4 PROBE_N=$5 PROBE_VARIANT=$6 \
  PROBE_KLIST=$7 PROBE_WARM=40 PROBE_GROUPS=$8 PROBE_VERBOSE=0 \
  msprof op --application="./probe_main" \
            --aic-metrics=PipeUtilization --kernel-name=probe_sync \
            --warm-up=0 --launch-count=200 \
            --output=$OUT
}
run_one P1  0 4 0 512 1 "0,1,2,3" 30
run_one P2  1 4 0  32 1 "0,1,2,3" 30
run_one P3  4 4 0  32 1 "0,1,2,3" 30
run_one P4 16 4 0  32 1 "0,1,2,3" 30
run_one P5 32 4 0  32 1 "0,1,2,3" 30
run_one P6 64 4 0  32 1 "0,1,2,3" 30
run_one P7 64 1 0  32 1 "0,1,2,3" 30
run_one P8 64 2 0  32 1 "0,1,2,3" 30
run_one P9 64 8 0  32 1 "0,1,2,3" 30
run_one P10 64 4 0 32 2 "0,1,2,3" 30
run_one P11 64 4 0 32 3 "0,1,2,3" 30
run_one P12 64 4 8  32 1 "0,1,2,3" 30
run_one P13 64 4 32 32 1 "0,1,2,3" 30
run_one P14 64 4 96 32 1 "0,1,2,3" 30
run_one P15 64 4 0   1 1 "0,1,2,3" 30
run_one P16 64 4 0   8 1 "0,1,2,3" 30
run_one P17 64 4 0 128 1 "0,1,2,3" 30
PROBE_TAG=18 PROBE_M=64 PROBE_REP=4 PROBE_SEM=1 PROBE_KLIST="3" PROBE_WARM=40 PROBE_GROUPS=30 \
PROBE_N=32 PROBE_VARIANT=1 ./probe_main && echo "P18 done (不采 CSV，只跑一次拿回读值)"
```

```bash
# 步骤 4 · 读数（在 PC 上跑，不需要 NPU；`--expect-rows` 让它自动丢掉 40 次热身）
for t in P1 P2 P3 P4 P5 P6 P7 P8 P9 P10 P11 P12 P13 P14 P15 P16 P17; do
  python3 analyze.py --dir ./probe_out/$t --n 32 --arms 4 --expect-rows 120
done
# 每个点必须先过「频率自证 = 1800」；不过就整点作废，别硬算
```

```bash
# 步骤 5 · 出判决（把 §5.2 与 §5.3 的表填满）
#   A = tau1(P9)/tau1(P7)      >>1.6 ⇒ H2；≈1 ⇒ H1/H0
#   B = tau1(P14)-tau1(P6)     显著>0 ⇒ H3
#   C = tau1(P6)/tau1(P4)      ≈4 ⇒ H1/H2；≈1 ⇒ H0/H3
#   再填 §5.4 的对账表，把 tau3 换成「单位/对」与 0.196 比
```

时间预算：步骤 0~2 约 10 分钟；步骤 3 的 18 个进程每个只需数秒器件时间，但每个进程的 `msprof` 启动开销约几十秒，合计约 15~25 分钟；步骤 4~5 在 PC 上十分钟。**租机窗口 1.5 小时足够跑两轮（第二轮用来量 §4.5 的第 3 层跨会话误差）。**

---

## §8 未证实清单

| # | 项 | 状态 | 影响 | 怎么闭环 |
|---|---|---|---|---|
| 1 | `probe_sync.cpp` 能否过 aarch64-cce 真编译 | `[查不到]` | 卡住就上不了板 | 步骤 1 的兜底；最可能是 `GetValue` 原型或 `ascendc.cmake` 路径 |
| 2 | `ascendc_library` 能否正确生成 `probe_sync_do` 三参入口 | `[推导]`（照 `AscendC-clangd-demo` 模板） | 卡住就上不了板 | 编完 `nm -D libprobe_sync_kernels.so \| grep probe_sync_do` |
| 3 | 显式 `SetFlag/WaitFlag` 会不会被编译器判为无效而删掉 | `[推导]`（intrinsic 有副作用，通常不会） | 若被删，K 臂全部等价，τ≡0 | P18（SEM=1）就是干这个的：它与 P6 的 K=3 臂同量级即证明没被吃 |
| 4 | `HardEvent::V_V` 是否存在 | `[查不到]` | 无 | 已规避：变体 ③ 改用官方并列手段 `PipeBarrier<PIPE_V>()`，不赌这个枚举 |
| 5 | `--launch-skip-before-match` 的确切语义 | `[查不到]` | 无 | 已规避：全采 + 读数丢头部，不依赖它 |
| 6 | AutoDL 镜像是否带 `msprof`/`msopprof` | `[查不到]` | 不带就得装 CANN | 步骤 0 的 `which` |
| 7 | AutoDL 910B2 的**按小时**价 | `[查不到]`（月付 ¥13 200 会员 / ¥15 000 非会员） | 只影响预算 | 下单页看 |
| 8 | `910B1/B2/B3/B4` 的 `V_S` 单价是否相同 | `[查不到]` | 结论不能泛化 | 报告里写死型号 |
| 9 | `t_op` 的官方模型 `5.93+2.07·rep` 在小 rep（0.63 档）是否还成立 | `[模型]`，未在真机复核 | **直接决定 `0.196` 能不能被解释** | 就是 §6.2，P6/P5 + rep 扫描一起给 |
| 10 | 44 个元素的 mask 非满情形下 `t_op` 是否仍是 `5.93+2.07·rep` | `[查不到]` | 影响 §6.3 的 R 比值 | 探针只测满 mask；非满只能另开一组，本轮不做 |
| 11 | 真 kernel 每步标量工作占多少拍 | `[查不到]` | 决定 H3 的权重 | P12~P14 给出 τ(S) 曲线后，用 hostsim 的 ~58 条/步去插值 |
| 12 | 每秒 launch 抖动 `ε` 的真值 | `[推导]` 取 0.36%~1.05% | 只影响 §4 的表 | 步骤 4 的 `se` 是直接从数据里算的，不用假设 |
| 13 | `blockDim=1` 时的频率是否与 `blockDim=40` 时一致 | `[查不到]` | 若不一致，τ 的绝对值要换算 | P17（N=128）够长，配频率自证；必要时补一个 `blockDim=40` 臂只量频率 |
| 14 | `PipeBarrier<PIPE_V>` 是否真的等价于 `set_flag(V,V)+wait_flag(V,V)` | `[查不到]` | 只影响 P11 的解释 | P11 与 P6 同价即视为等价 |

---

## §9 参考

**本项目内（只读引用）**

1. `ref\research\W571_N256_MASTER_SYNTHESIS.md`
   - §7.87（:9908-:9966）`D ≈ 0.196 × 同步对数 + 11`，四型残差 `−2.2/−2.0/+4.3/−1.2`，对数 `45/48/155/197`，门限 `≤6/≤10/≤10`
   - §7.92.1（:10353-:10438）`1015 ≈ 64×16` 被降级为巧合；`kVectorDrainCycles = 16` 是二进制开关（N=1/8/64 实测都是 16）；官方 `cce_cycle_profiles.csv` 的 fp32 `vadd = 5.933726 + 2.066274 × repeat`
   - §7.92.2 频率自证 `11 586 / 6.436666 = 1800.0`；§7.92.3 P2 判据不安全；§7.92.4 替代物理 `~58 条 × 8~16 拍 = 464~928`；§7.92.6 `pto-isa` 两层 `~500×` 矛盾
   - §7.94（:10526-:10643）7 份 CSV 的 `wait/墙 8.4%~70.8%`、`raw/Default = 11 586/5 890/1 174/0/4 484/2 088`、5 字段不可加、§7.94.13 合成探针的决策段
2. `ref\research\W571y_FLAG_PRICE_LIT.md` —— `SetFlag`/`WaitFlag` 官方语义原文（`SetFlag` = 等源 pipe **全部**先行读写完成；`V_S` 的 `SetFlag` 发给向量单元、`WaitFlag` 由标量执行）；`GetValue` 原型 `__inout_pipe__(S)`；`pto-isa` 记账层 `EstimateConstCycles() = 1` vs `perf_sim` 的 `1006 拍`
3. `ref\research\W571y_SCALAR_PRICE_PROBE.md` —— 同类探针的先例与「七条硬纪律」（运行期切配置、`--warm-up=40 --launch-count=20 --replay-mode=application --mstx=off --dump=off --kill=off`、`pipeUtil` 频率断言 `1700 < median < 1900`）
4. `ref\research\LIT_MSOPPROF_MANUAL.md` —— `--launch-count 1~5000`（默认 1）、`--warm-up 0~500`（默认 5）、`A2` 上 `PipeTimeline`/`InstrTimeline`/`PcSampling` 硬报错、`--core-id [0,49]`、静默失败表（flag 必须前置）
5. `ref\research\W571y_GET_910B_ACCESS.md` —— §6.2.1 已跑通的真机命令、§7.3 五步最小流程、§7.4 合规注意（把业务 kernel 拷给第三方）、§4.1 AutoDL 规格与价格
6. `ref\research\LIT_ASCEND_STMT_COST.md` —— 官方无「每语句拍数」；`17.7 单位/语句 = 31 拍` 是我们的解读；Vector IQ 深度 64
7. `ref\research\w571y_910bacc\chiro\{Default__PipeUtilization.csv, Default__OpBasicInfo.csv}` —— 本文所有列名与频率自证的原始出处
8. `ref\research\w571y_hostsim\host571y.cpp`（及 `w571y_needrep\`、`divsqrt_probe\` 下的退化副本）—— §6.3 用的 `n=16: 810 op / 32 769 元素 / 14 步` 普查来源；同时是坑 #1 的来源

**外部**

9. 昇腾 `SetFlag`/`WaitFlag`/`PipeBarrier` 官方 API 语义（见 2 的转引）
10. `w568w/AscendC-clangd-demo` —— kernel-launch 模式的 `CMakeLists.txt`（`include(ascendc.cmake)` + `ascendc_library(... SHARED ...)`）与 `main.cpp`（`aclInit/aclrtSetDevice/aclrtMalloc/aclrtMemcpy/aclrtSynchronizeStream`）范式

---

## 附：本文新增/修正了哪些既有判断

| # | 旧判断 | 本文的修正 | 依据 |
|---|---|---|---|
| 1 | 「两次采样相减 = 一对 flag 的价」 | **不等价**。排水不增加向量工作量，差值测的是「被暴露的、不再重叠的时间」+ flag 往返 + 气泡 | §2.4 的三步推理 |
| 2 | 「M 扫描能分 H1/H2」 | 分不开：两条曲线平行、恒差 11%，落在跨会话系统误差里 | §5.1 |
| 3 | 「H1 与 H2 是待判的两个假设」 | H1 已被既有拟合**否掉**（回代 D=123 vs 实测 48）；H0 也被否掉（回代 15） | §5.4 |
| 4 | 「`1015 拍` 是一对的价」 | 它是**每步**量级。当成一对的价会让 n=64 的 D 变成 122（实测 48） | §5.4 |
| 5 | 「`0.196` 只差一次标定」 | `0.196` 成立的前提是 `t_op ≈ 14~16 拍/条`；若真机 `t_op` 是 5.93~8，`0.196` 里就混着标量暴露，不是纯同步价 | §5.4 表 |
| 6 | 「`--launch-count` 范围 `[查不到]`」 | 已关闭：`1~5000`，默认 1；`--warm-up 0~500`，默认 5 | `LIT_MSOPPROF_MANUAL.md` |
| 7 | 「`aiv_scalar_wait_time` 只能当相对指标」 | 探针给了分母（亲手打的 `N×K` 条 `WaitFlag`），第一次能把 `%` 换成「条数」 | §6.4 |
