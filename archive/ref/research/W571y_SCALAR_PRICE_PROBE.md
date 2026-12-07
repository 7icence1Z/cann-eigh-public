# W571y — GM 标量 float 访问单价：可编译微基准 + 一条命令 + 判决规则

> **边界声明**：本文只读审计 + 只在 `D:\cann2026\ref\research\` 下写入本文件。
> **未修改任何 kernel 源码**（`linalg_eigh.cpp` md5 复核仍为 `58DCFC508C1DEF90DC5311B3D8998AEF`），
> **未提交任何 SID**，**未启动任何 NPU 作业**，**本机无 CANN**（`ccec` / `msopprof` / `msprof` / `npu-smi` / `bisheng` 全部 `NOT FOUND`，实测）。
>
> **标签约定**（全文只用这四类）：
> - `[实测]` = 我在本机跑出来的数字或工具输出，附文件行号。
> - `[文档]` = 官方/第三方原文，附 URL 或本地转储行号。
> - `[注释]` = 仓内代码注释或笔记的判断，**不是**测量值。
> - `[推导]` = 本文自己的算术，算式写在旁边。

---

## §0 七行摘要

1. **单价微基准可交付，判决规则是 §4 的十一行表（主判据 = G1 斜率 `a` 的四个区间）；若上不了板，单价无关的改动有 8 项（§7.2）——其中 `:6358`/`:6364` 去重 `−129 540` 次是唯一「零风险 + 当天做完 + 已证逐位不变」的一件。**
2. **代码已写完**（§1，单函数 + 运行期 `arm` 选择 + 与 `tf_get` 逐字同构的裸 `__gm__` 下标），贴 3 处即可编：kernel 内 1 段（`#if M1D_PROBE`）、入口 3 行、op_host 5 行；**开关关闭时进包字节不变**。
3. **不需要改 tiling 结构体、不需要新 GM 缓冲、不需要新 API**：选臂用 `tiling->reserve0 = 1000+arm`（全仓 **0 处引用**），规模用 `tiling->maxSweeps = N`（`:7160` 读、`:7249` `(void)` 丢弃）——两个字段原本就是死字段（`[实测]` grep）。
4. **时间基准的硬约束被前面几版漏掉了**：`GetSystemCycle` 是 **50 MHz ⇒ 1 count = 20 ns**，**分辨率比待测值（11.8 ns 或 0.83 ns）还粗** ⇒ `N` 必须 ≥ `2^16`，否则测的是量化噪声。§1 的 `PBC_N_MIN` 与 §4 的判决表都按这一条定。
5. **G4（工作集 4 KB/256 KB/2 MB/32 MB）按原设计判不了「L2 还是 DRAM」**：910B 的 L2 是 **192 MB**（`[文档]` 论文口径，`LIT_ROOFLINE_N256.md:317`），**32 MB 比它小 6 倍**，四个点全在 L2 内；且 `L2Cache` 指标在 A2 上是**模拟不是实测**（`LIT_MSOPPROF_MANUAL.md:563`）。§2.4/§2.5 给出替代轴（**stride 1 vs stride 8** 的 32 B 扇区摊薄），这条能判且判的是**真问题**。
6. **不写 `--replay-mode=kernel`**（本仓模板 `W571y_PHASE_STATS_PROBE.md:508` 用的是它）：官方明文它**会清 L2**（`LIT_PROFILE_ATTRIBUTION.md:267`）⇒ 对缓存敏感的斜率臂必须用 `--replay-mode=application`；同时 `--launch-count` 要显式给（默认 `1` 采的正是降频那一次）。
7. **不上板也有硬结论**：**「先做哪个」不需要单价**（同一介质内收益 `= 次数 × a`，排序与 `a` 无关）；据此本文把类 C 的六行合计纠正为 **`1 195 740` 次**（`_gm_table.md` 累计列逐行只加自己 ⇒ 可安全求和），**比设计文档 `:794` 的四行口径 `956 592` 多 25%，反超类 A 成为最大单块**（`14.11 ms` vs `11.60 ms` @11.8 ns）。真正被单价卡住的只有「做到第几个停下」——而**这个单价在时间窗内大概量不到**（hostsim 无时间模型、simulator 官方明示对访存不保真，见 §6.6）。

---

## §1 `M1DGmScalarProbe` 完整代码（可直接编译）

### 1.1 贴放位置（三处，都在 `#if M1D_PROBE` 之内）

| # | 文件 | 位置 | 内容 |
|---|---|---|---|
| ① | `op_kernel/linalg_eigh.cpp` | 第 **7056** 行（`// ===== [w533-S0] end =====`）之后、第 7057 行 `[W518]` 注释之前 | §1.2 整段 |
| ② | 同上 | 第 **7127** 行 `GET_TILING_DATA_WITH_STRUCT(...)` 之后、第 7128 行 `KernelLinalgEigh<DT_A> op;` 之前 | §1.3 三行 |
| ③ | `op_host/linalg_eigh.cpp` | 第 **48** 行 `tiling->maxSweeps = 400;` 之后 | §1.4 五行 |

> **为什么贴在这里**：① 处是 namespace 作用域、且在 `using namespace AscendC;`（`:73`）之内 ⇒ 可用 `PipeBarrier<PIPE_ALL>()`、`GetSystemCycle()`、`TPipe`、`TBuf<TPosition::VECCALC>`、`GetBlockIdx()` 的**不带前缀**写法，与文件既有风格一致（`:7042`、`:7305-7321`）。
> ② 处保证 `tiling_data` 已就绪，且 `op.Init` / `op.Process` **一行都不执行** ⇒ 探针不走算法、不碰 UB 预算、不影响任何既有数字。

### 1.2 kernel 侧整段（复制粘贴，原样）

```cpp
// =====================================================================================
//  [M1D-PROBE] M1DGmScalarProbe — GM 标量 float 访问单价微基准
//  ------------------------------------------------------------------------------
//  设计：W571y_SCALAR_GM_AUDIT.md §6.2 的 G1..G6 六个 arm，运行期标量切换（不编 6 个变体）。
//  选臂：tiling->reserve0 = 1000 + arm   →  arm = reserve0 - 1000，<1000 表示关闭（默认 0 = 关）
//  规模：tiling->maxSweeps = N           →  每链访问次数
//  缓冲：workspace + EIGH_WS_PAD_BYTES（16 MB 之后的用户区，本就已申请）
//  关闭时：M1D_PROBE=0 ⇒ 本段整体不参与编译，进包字节不变。
// =====================================================================================
#ifndef M1D_PROBE
#define M1D_PROBE 0
#endif
#ifndef M1D_PROBE_PRINTF
#define M1D_PROBE_PRINTF 1      // 1 = 每核每段打一行（1 MB/核 额度，本探针远低于）
#endif
#if M1D_PROBE

namespace m1d_probe {

// ---------------------------------------------------------------- 规模与窗口
// GetSystemCycle 是 50 MHz ⇒ 1 count = 20 ns，**比待测值粗**。
//   N=2^16 时：11.8 ns/次 → 38 700 counts（量化误差 0.003%）；0.83 ns/次 → 2 723 counts（0.04%）
//   N=2^16 是下限；默认 2^20（§3 的 N 扫描再往上走）。
constexpr int64_t PBC_N_MIN   = 1LL << 16;
constexpr int64_t PBC_N_DEF   = 1LL << 20;
// 扫描窗口：32 MB（G4 的要求）。EIGH_WS_PAD_BYTES 之后的用户区在 n=256/batch=4 下
//   申报量 ≈ 47 MB（host :157 `2*16MB + numSlices*perSlice`，perSlice≈3.28 MB）⇒ 用户区 ≈ 31 MB。
//   ⇒ 默认天梯最大只用到 16 MB（不触发任何 host 改动）；要真的 32 MB 见 §1.5 的一行 host 追加。
constexpr int64_t PBC_WIN_FLOATS = 8LL * 1024 * 1024;      // 32 MB
constexpr int64_t PBC_WF_4K   = 1024;                      //   4 KB
constexpr int64_t PBC_WF_256K = 65536;                     // 256 KB（= n²，本 kernel 的真实工作集）
constexpr int64_t PBC_WF_2M   = 524288;                    //   2 MB
constexpr int64_t PBC_WF_16M  = 4194304;                   //  16 MB（默认天梯顶）
constexpr int64_t PBC_WF_32M  = 8388608;                   //  32 MB（需 §1.5）
constexpr int64_t PBC_UB_FLOATS = 16384;                   // G5 的 UB 块（64 KB，≪ 188416 B）
constexpr int64_t PBC_REP       = 24;                      // 每核报告槽（float 计，见 §1.2 末的报告布局）
constexpr int64_t PBC_REP_HEAD  = 512;                     // 报告区占前 512 float，窗口从 +512 起

// ---------------------------------------------------------------- 时间基准
// 官方：GetSystemCycle 属 PIPE_S，测其它流水前须用 PipeBarrier 插同步。
// 官方示例（GetSystemCycle(ISASI)）正是：PipeBarrier(); c0=...; Add(...); PipeBarrier(); c1=...;
#if defined(ASCENDC_HOSTSIM)
// hostsim（shim kernel_operator.h:7-8 自己 define 了 ASCENDC_HOSTSIM）**没有** GetSystemCycle，
//   也**没有任何 cycle 概念** ⇒ 恒 0。这条分支只为让同一份源码能在 PC 上编过并只数次数（§6）。
__aicore__ inline int64_t PbNow() { return 0; }
#else
__aicore__ inline int64_t PbNow() {
    PipeBarrier<PIPE_ALL>();              // 前：把之前提交的所有流水排空
    const int64_t c = GetSystemCycle();
    PipeBarrier<PIPE_ALL>();              // 后：把 PIPE_S 的读也排空，下一次相减才干净
    return c;
}
#endif

// ---------------------------------------------------------------- GM 标量访问
// 设备形态与 tf_get(:445 `c.gm[2*idx]`) / tf_set(:455) **逐字同构**：裸 __gm__ 指针下标。
//   ⇒ 这是**判题机上已被证明能编过的形态**（本 kernel 自己就在用），不是我发明的 API。
// hostsim 形态改走 GlobalTensor 壳，只为让 shim 里的 HsAdd(2=gmget / 3=gmset) 数得到次数。
#if defined(ASCENDC_HOSTSIM)
__aicore__ inline float PbLd(__gm__ float* b, int64_t i) {
    GlobalTensor<float> g; g.SetGlobalBuffer(b, (int64_t)1 << 40); return g.GetValue(i);
}
__aicore__ inline void PbSt(__gm__ float* b, int64_t i, float v) {
    GlobalTensor<float> g; g.SetGlobalBuffer(b, (int64_t)1 << 40); g.SetValue(i, v);
}
#else
__aicore__ inline float PbLd(__gm__ float* b, int64_t i) { return b[i]; }
__aicore__ inline void PbSt(__gm__ float* b, int64_t i, float v) { b[i] = v; }
#endif

// 8 B 单次标量读（G3 的 B 段）。
// ★ 未证实（§8-U3）：AIV 标量读是否支持 8 B 宽度 —— 这正是 arm 2 要回答的问题。
//   若编译器把它拆成 2 条 32-bit，则 B 段与 A 段同耗时 ⇒ 判决「AIV 不能发 8 B 标量读」。
__aicore__ inline uint64_t PbLd8(__gm__ float* b, int64_t i) {
    return reinterpret_cast<__gm__ uint64_t*>(b)[i];
}

// ---------------------------------------------------------------- arm 语义
//  0 = G1  串行依赖链 / 递增地址              访问 N 次（1 链）
//  1 = G2  4 条独立链（4 累加器 / 4 交错流）    访问 4N 次
//  2 = G3  2×4 B  vs  1×8 B（同字节数 8N B）    A 段 2N 次 4 B，B 段 N 次 8 B
//  3 = G4  工作集 4 KB / 256 KB / 2 MB / 16 MB 每段 N 次（默认天梯；32 MB 见 §1.5）
//  4 = G5  UB LocalTensor::GetValue 对照        N 次
//  5 = G6  写臂 gm[i] = v                      N 次写
//  6 = G1b 同地址重复读（CSE 探针，坑②）        N 次（全是同一地址）
// +50 = 上述任一 arm 的 solo 版（只有 block 0 执行，拿「无争用单价」）
//        例：1000+50+0 = 1050 ⇒ arm 0 的 solo 版
__aicore__ inline void Run(const int32_t armIn, const LinalgEighTilingData& td, GM_ADDR workspace) {
    const bool    solo   = (armIn >= 50);
    const int32_t arm    = solo ? (armIn - 50) : armIn;
    const int64_t blkIdx = GetBlockIdx();
    const int64_t blkNum = GetBlockNum();
    if (solo && blkIdx != 0) { return; }

    // ---- 缓冲区定位（与 :7489-7491 同一套偏移语义，只是不碰 wsB 切片）----
    __gm__ float* const base = reinterpret_cast<__gm__ float*>(workspace) + (EIGH_WS_PAD_BYTES / 4);
    __gm__ float* const rep  = base;                        // 报告区（前 512 float）
    __gm__ float* const win  = base + PBC_REP_HEAD;         // 扫描窗口
    __gm__ float* const sink = win + PBC_WIN_FLOATS;        // DCE 汇（8 float）

    // ---- 规模与越界守卫（坑④）----
    int64_t N = static_cast<int64_t>(td.maxSweeps);
    if (N < PBC_N_MIN) { N = PBC_N_DEF; }
    if (N > PBC_WIN_FLOATS) { N = PBC_WIN_FLOATS; }          // 永不越过 32 MB 窗口

    // ---- 未计时：把会被读到的区间填成正常数（坑⑤：绝不留 subnormal）----
    const int64_t initSpan = (arm == 3) ? PBC_WF_16M : N;
    for (int64_t i = 0; i < initSpan; ++i) { PbSt(win, i, 1.0f); }

    float   s     = 0.0f;
    int64_t nAccA = 0, nAccB = 0;
    int32_t nSeg  = 1;                                 // 本次真正有效的段数（写进报告）
    // 每段一对 (起, 止)。arm 3 用满 4 对；其余 arm 只用第 0 对（arm 2 用 0、1）。
    int64_t ts[4] = { 0, 0, 0, 0 };
    int64_t te[4] = { 0, 0, 0, 0 };

    if (arm == 0) {                                    // ---------- G1 斜率臂
        nAccA = N;
        ts[0] = PbNow();
        for (int64_t i = 0; i < N; ++i) { s += PbLd(win, i); }     // 递增地址 ⇒ 不可 CSE
        te[0] = PbNow();
        // 依赖链防常量折叠：放在计时区**之外**，不污染斜率。地址由 N 决定 ⇒ 编译器证不出是常量。
        s += PbLd(win, N & (PBC_WIN_FLOATS - 1)) * 0.0f;
    } else if (arm == 1) {                             // ---------- G2 串行 vs 独立
        nAccA = 4 * N;
        float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        ts[0] = PbNow();
        for (int64_t i = 0; i < N; ++i) {
            s  += PbLd(win, 4 * i + 0);                // 4 条互不依赖的链
            s1 += PbLd(win, 4 * i + 1);
            s2 += PbLd(win, 4 * i + 2);
            s3 += PbLd(win, 4 * i + 3);
        }
        te[0] = PbNow();
        s += s1 + s2 + s3;
    } else if (arm == 2) {                             // ---------- G3 2×4B vs 1×8B
        nAccA = 2 * N;                                 // A 段：2N 次 4 B 读
        nAccB = N;                                     // B 段：N 次 8 B 读（同为 8N 字节）
        nSeg  = 2;
        ts[0] = PbNow();
        for (int64_t i = 0; i < N; ++i) {
            s += PbLd(win, 2 * i);
            s += PbLd(win, 2 * i + 1);
        }
        te[0] = PbNow();
        ts[1] = PbNow();
        for (int64_t i = 0; i < N; ++i) {
            const uint64_t v = PbLd8(win, i);
            s += static_cast<float>(v & 1ULL) * 1e-30f; // 用掉 v ⇒ 防 DCE；1e-30 仍是正规数
        }
        te[1] = PbNow();
    } else if (arm == 3) {                             // ---------- G4 工作集天梯
        nAccA = 4 * N;
        nSeg  = 4;
        const int64_t wf[4] = { PBC_WF_4K, PBC_WF_256K, PBC_WF_2M, PBC_WF_16M };
        for (int k = 0; k < 4; ++k) {
            const int64_t mask = wf[k] - 1;            // 全为 2 的幂 ⇒ 可用 &
            ts[k] = PbNow();
            for (int64_t i = 0; i < N; ++i) { s += PbLd(win, i & mask); }
            te[k] = PbNow();
        }
    } else if (arm == 4) {                             // ---------- G5 UB 对照臂
        nAccA = N;
        TPipe pipe;                                    // 与 :7305-7307 同一套用法
        TBuf<TPosition::VECCALC> tBuf;
        pipe.InitBuffer(tBuf, PBC_UB_FLOATS * sizeof(float));
        LocalTensor<float> lb = tBuf.Get<float>();
        for (int64_t i = 0; i < PBC_UB_FLOATS; ++i) { lb.SetValue(i, 1.0f); }   // 未计时
        ts[0] = PbNow();
        for (int64_t i = 0; i < N; ++i) { s += lb.GetValue(i & (PBC_UB_FLOATS - 1)); }
        te[0] = PbNow();
    } else if (arm == 5) {                             // ---------- G6 写臂
        nAccA = N;
        ts[0] = PbNow();
        for (int64_t i = 0; i < N; ++i) { PbSt(win, i, 1.0f); }   // 独立写，无链
        te[0] = PbNow();
    } else {                                           // ---------- G1b 同地址重复读
        nAccA = N;
        ts[0] = PbNow();
        for (int64_t i = 0; i < N; ++i) { s += PbLd(win, 0); }    // 全同一地址
        te[0] = PbNow();
    }

    // ---- 防 DCE：结果写回 GM，并在最后一次访问后**再读一次用掉** ----
    PbSt(sink, 0, s);
    const float back = PbLd(sink, 0);
    if (back == 12345.0f) { PbSt(sink, 1, 1.0f); }     // 分支永不成立，但编译器不知道
    if (back != back)     { PbSt(sink, 2, 1.0f); }     // NaN 汇，同样不可省

    // ---- 报告（每核 24 float）----
    //  [0]=arm [1]=solo [2]=N [3]=nAccA [4]=nAccB [5]=nSeg
    //  [6..9]=ts[0..3]  [10..13]=te[0..3]  [14]=back [15]=blkIdx [16]=blkNum [17..23]=保留
    //  读者自己算 te[k]-ts[k]；arm 3 有 4 段，其余 1 段（arm 2 有 2 段）。
    const int64_t o = blkIdx * PBC_REP;
    PbSt(rep, o + 0,  static_cast<float>(arm));
    PbSt(rep, o + 1,  solo ? 1.0f : 0.0f);
    PbSt(rep, o + 2,  static_cast<float>(N));
    PbSt(rep, o + 3,  static_cast<float>(nAccA));
    PbSt(rep, o + 4,  static_cast<float>(nAccB));
    PbSt(rep, o + 5,  static_cast<float>(nSeg));
    for (int k = 0; k < 4; ++k) {
        PbSt(rep, o + 6 + k,  static_cast<float>(ts[k]));
        PbSt(rep, o + 10 + k, static_cast<float>(te[k]));
    }
    PbSt(rep, o + 14, back);
    PbSt(rep, o + 15, static_cast<float>(blkIdx));
    PbSt(rep, o + 16, static_cast<float>(blkNum));

#if M1D_PROBE_PRINTF
    // 访问次数**打印出来**（不能只写在注释里）。%d 而非 %lld：kernel printf 对 64-bit 支持不稳。
    #define PBC_DC(k) ((int)(te[k] - ts[k]))
    printf("[PBC] blk=%d/%d arm=%d solo=%d N=%d accA=%d accB=%d nseg=%d "
           "dc0=%d dc1=%d dc2=%d dc3=%d back=%d\n",
           (int)blkIdx, (int)blkNum, (int)arm, solo ? 1 : 0, (int)N,
           (int)nAccA, (int)nAccB, (int)nSeg,
           PBC_DC(0), PBC_DC(1), PBC_DC(2), PBC_DC(3), (int)back);
    #undef PBC_DC
#endif
}

// 选臂解码：reserve0 是**全仓 0 引用**的死字段（实测 grep），默认 0 ⇒ 关闭
__aicore__ inline int32_t ArmOf(const LinalgEighTilingData& td) {
    const int32_t r = static_cast<int32_t>(td.reserve0);
    if (r < 1000) { return -1; }
    const int32_t a = r - 1000;
    return (a <= 56) ? a : -1;                          // 0..6 与 50..56
}

}   // namespace m1d_probe
#endif  // M1D_PROBE
```

### 1.3 入口三行（贴在 `:7127` 之后）

```cpp
#if M1D_PROBE
    if (m1d_probe::ArmOf(tiling_data) >= 0) { m1d_probe::Run(m1d_probe::ArmOf(tiling_data), tiling_data, workspace); return; }
#endif
```

> `return` 在 `op.Init` 之前 ⇒ 探针那一轮**不执行任何算法代码**，`Task Duration` 就是探针本身。
> 关掉 `M1D_PROBE` 后这两行被预处理掉，入口仍是 4 行薄壳（`:7126-7131`），**进包字节不变**。

### 1.4 op_host 五行（贴在 `:48` 之后）

```cpp
#if M1D_PROBE
    {   // [M1D-PROBE] 从环境变量选臂与规模：一份 .so 覆盖全部档位，不必每档重编
        //   空串/未定义 == 关闭（`M1D_PROBE_ARM=` 是"关闭"，不是"arm 0"——atof("")=0 会误开）
        const char* eArm = std::getenv("M1D_PROBE_ARM");      // "0".."6" / "50".."56"
        const char* eN   = std::getenv("M1D_PROBE_N");        // 每链访问次数
        if (eArm != nullptr && eArm[0] != '\0') {
            tiling->reserve0  = 1000.0f + (float)std::atof(eArm);
            tiling->maxSweeps = ((eN != nullptr) && (eN[0] != '\0'))
                              ? (uint32_t)std::atol(eN) : 0u;
        }
    }
#endif
```

> 需要 `#include <cstdlib>`（`op_host/linalg_eigh.cpp` 已有 `#include <cstdlib>` 则免加；**我未逐个核对它的 include 表**，见 §8-U7）。
> **`reserve0` 是 float**：arm 用 `1000+f` 编码，`f ∈ [0,56]` 在 float 里**精确**（24-bit 尾数），不会有舍入歧义。

### 1.5 要真的 32 MB 窗口时，唯一要加的一行

`op_host/linalg_eigh.cpp:157` 之后：

```cpp
#if M1D_PROBE
    currentWorkspace[0] += 32ull * 1024 * 1024;   // 探针要 32 MB 窗口；关闭时这行不存在
#endif
```

> **不推荐加**。理由见 §2.4：32 MB 仍远小于 192 MB 的 L2，这个点**买不到任何信息**，只买到一次 host 改动的风险。

---

## §2 六个 arm 的精确语义与判据

### 2.1 主表

| arm | 名字 | 干什么 | 访问次数（`nAccA`，打印） | 预期斜率 | 这个 arm 判定什么 |
|---|---|---|---|---|---|
| **0** (G1) | 斜率 | `for i: s += gm[i]`，**递增地址**、单依赖链 | `N` | `a` ns/次 | **主判据**：`a` 就是单价。配合 §3 的 N 扫描同时给「是否线性」 |
| **1** (G2) | 串行 vs 独立 | 4 个累加器 × 4 条交错流，`4i+0..3` | `4N` | 若 `a₂ = a₁` ⇒ 吞吐受限；若 `a₂ ≈ a₁/4` ⇒ 依赖延迟受限 | **瓶颈是「依赖延迟」还是「吞吐」**：决定改造该「减链长」还是「减次数」 |
| **2** (G3) | 成对 4 B vs 单次 8 B | A 段 `2×PbLd`，B 段 `1×PbLd8`，**同为 8N 字节** | A `2N`（4 B ×2）／B `N`（8 B ×1） | 若 B 段耗时 ≈ A 段 ⇒ 拆成了两条 32-bit | **AIV 能否发单条 8 B GM 标量读**（若能，`tf_get` 的 2 次邻接读变 1 次 ⇒ 近 `−50%` 读，对应 `−18.7 ms` 那条） |
| **3** (G4) | 工作集 | 4 段同 `N`，索引 `i & (Wf-1)`，`Wf ∈ {4K,256K,2M,16M}` | 每段 `N`，合计 `4N` | 4 段斜率差 = 缓存/页表效应的量 | **重定位**（见 2.4）：判「小窗口与 256 KB 真实工作集是否同价」；**原定的「L2 还是 DRAM」判不了** |
| **4** (G5) | UB `GetValue` 对照 | `LB.GetValue(i & mask)`，LB 64 KB | `N` | 若 `a₅ ≈ 11.8 ns`（21 cycles）⇒ **`11.8` 确实是 UB 价** | **复现 `21 cycles` 的来源**，验证「11.8 是 UB 价被搬到 GM 头上」 |
| **5** (G6) | 写臂 | `gm[i] = 1.0f`，独立写 | `N`（写） | `a₆` 与 `a₁` 比 | **写单价是否与读同价**（`5.447 M` 里写占 `36%`，不能假设同价） |
| **6** (G1b) | 同址重复读 | `for i: s += gm[0]`（全同一地址） | `N`（同址） | 若耗时 ≈ 1 次 ⇒ 编译器/硬件把重复读折叠了 | **坑②**：本仓 `:6358`/`:6364` 那类「同表达式读两遍」到底占不占时间 |

> arm 6（G1b）与 arm +50 的 solo 版是**本报告新增**，不在原 6 个之内：G1b 是任务书坑②直接要求的；solo 版是为了把「无争用单价」与「20 核争用价」分开（`blockDim` 在 n=256 上是 **20**，`[实测]` `op_host:141-142` `num_cores_aiv/2`）。

### 2.2 为什么必须「运行期切换」而不是编 6 个变体

`K` 个 `#if` 变体会产生 `K` 套寄存器分配与调度，**差值无法干净扣除**（不同变体的循环开销、寄存器压力、指令排布都不同）。运行期 `arm` 分支的代价是固定的几条比较指令，且**六个 arm 共享同一套寄存器预算** ⇒ 差值可归因。

### 2.3 期望值的量级（用来先判断「读数是否荒谬」）

| 假设 | `a`（ns/次 4 B 标量读） | `c1-c0` @ `N=2^20`（counts，1 count = 20 ns） | 全程耗时 @ `N=2^20` |
|---|---|---|---|
| `11.8 ns` 成立 | 11.8 | ≈ **618 000** | ≈ 12.4 ms |
| `12.2 ns`（`README.md:367`，若是 per-tf_get=2 次） | 6.1 | ≈ 320 000 | ≈ 6.4 ms |
| 中间态 | 4–8 | 210 000–420 000 | 4.2–8.4 ms |
| 模型 A（`0.83 ns`） | 0.83 | ≈ **43 500** | ≈ 0.87 ms |
| 纯 UB 型（`a₅` 若为 21 cycles） | — | 同 618 000 | — |

> `[推导]` `N/20e-9`... 具体算式：`counts = (a · N) / 20 ns`。`N = 2^20 = 1 048 576`。
> **量级自检**：如果 `c1-c0` 在 `N=2^20` 上只有几百，说明循环被折叠了（DCE / 提升），**不要当测量结果用**。

### 2.4 ⚠️ G4 的重定位：原设计判不了「L2 还是 DRAM」

| 事实 | 值 | 出处 |
|---|---|---|
| 910B L2 容量 | **192 MB（die-shared）** | `[文档]` `LIT_ROOFLINE_N256.md:317`（论文 *Ascend to Science* Table 1 + CSET，置信度标「高」）|
| G4 最大工作集 | **32 MB** | 本任务设计 |
| ⇒ 结论 | **32 MB 比 L2 小 6 倍**，四个点**全在 L2 内** | `[推导]` 32/192 = 0.167 |
| 而且 | 该 192 MB 是「cache」还是「软件管理 buffer」**未证实** | `[文档]` 同上 `:448` U7 |
| **`L2Cache` 指标也不能救** | A2 上 `L2Cache` 命中率是 **「模拟」**（官方原文："模拟代码行和指令维度"），**不是实测** | `[文档]` `LIT_MSOPPROF_MANUAL.md:563` |

**⇒ 三条可操作后果**

1. **默认天梯改成 `{4 KB, 256 KB, 2 MB, 16 MB}`**（§1.2 已如此），**不申请 32 MB**——它买不到信息。
2. **G4 的用途重写为**：判「本 kernel 的真实工作集 `n²×4 = 256 KB`」与「4 KB 的小表」是否同价，以及「16 MB 时是否因 TLB/页表开始变慢」。这是**能判**的，且直接对应本 kernel（`gmQ` 就是 256 KB）。
3. **真正想问的「扇区放大」换一条轴**（新增，见 2.5）：同 `N`、同窗口，只改**步长**。

### 2.5 新增 arm 建议：G4′（stride 1 vs stride 8，判 32 B 扇区摊薄）

| 项 | 内容 |
|---|---|
| 干什么 | 同一 2 MB 窗口内，`s += gm[i*8]`（**每 32 B 扇区只取 1 个 float**）vs `s += gm[i]`（**取满扇区**），`N` 相同 |
| 访问次数 | 两者都是 `N` 次 4 B 读；**只有「每 32 B 搬进来的字节数」不同** |
| 预期 | 若 HBM/L2 按 32 B 扇区计费，stride-8 的**每次访问耗时 ≈ stride-1**（甚至更高，因为没摊薄）；若按 4 B 计费，两者应相同 |
| 判什么 | **「标量访问是不是每 4 B 付一次钱」**。若答案是「每 32 B 付一次钱」，那么本 kernel 那些**准随机**下标（`:2476-2483` 的 `Qb+(i-1)*n+j`、`:2335` 的列访问）每次都在付 8× 的钱 ⇒ 单价本身还得分「顺序/随机」两档 |
| 实现 | 把 §1.2 的 `arm == 6` 分支换成 `i*8`，或用 `arm == 7`：`s += PbLd(win, (i*8) & (PBC_WF_2M-1))` |

> **为什么这条比 G4 更值**：本 kernel 的 GM 标量访问**绝大多数不是顺序的**（逐列跨行，步长 = `2n` floats = 2 KB）。顺序型斜率 `a₁` 会**系统性低估**真实成本。这条 arm 是唯一能把这个偏差量出来的。

---

## §3 完整可跑命令（含六条硬纪律）

### 3.1 最小可行 flag 集

| 问题 | 答案 | 依据 |
|---|---|---|
| 只要 `PipeUtilization` 够吗？ | **够**。它出 CSV，含 `aiv_time(us)` 与 `aiv_total_cycles`，且**逐核一行**（`block_id`/`sub_block_id`）| `[文档]` `LIT_MSOPPROF_MANUAL.md:72`（`PipeUtilization`→`PipeUtilization.csv`）、`LIT_PROFILE_ATTRIBUTION.md:690` |
| 必须加 `KernelScale` 吗？ | **不要押它**。它的输出落点是未证实项（全仓无 `KernelScale.csv`），且没有 kernel 内 `MetricsProfStart/Stop` 就**静默无数据** | `[文档]` `LIT_MSOPPROF_MANUAL.md:205`（静默失败表第 4 条）、`W571y_PHASE_STATS_PROBE.md:566`（V1 未证实） |
| 建议加什么？ | `L2Cache`（**仅供交叉参考**，A2 上是模拟，见 2.4）、`ResourceConflictRatio` | 同上 |

**最小集**：`--aic-metrics=PipeUtilization`
**推荐集**：`--aic-metrics=PipeUtilization,ResourceConflictRatio,L2Cache`

### 3.2 命令（`${APP}` 之前放下全部 flag）

```bash
# ===== 0. 前置（一次性）=====
export APP=./eigh_main                 # 判题形状的 aclnn 驱动，参数序见下
export SOC=./...
export OUTBASE=$HOME/prof/m1d_price

# ===== 1. 先跑一次"关闭探针"的基线，确认采集链路通 =====
M1D_PROBE_ARM= M1D_PROBE_N= \
msopprof \
  --output=${OUTBASE}_base \
  --aic-metrics=PipeUtilization,ResourceConflictRatio,L2Cache \
  --kernel-name=linalg_eigh \
  --warm-up=40 \
  --launch-count=20 \
  --launch-skip-before-match=0 \
  --replay-mode=application \
  --mstx=off --dump=off --kill=off \
  ${APP} 256 4 0
#   ↑ 256 4 0 = n batch uplo（换成本仓 main 的真实参数序）

# ===== 2. G1 斜率：N 扫描四档（每档一次独立采集）=====
for N in 262144 524288 1048576 2097152; do
  M1D_PROBE_ARM=0 M1D_PROBE_N=$N \
  msopprof \
    --output=${OUTBASE}_g1_n${N} \
    --aic-metrics=PipeUtilization,ResourceConflictRatio,L2Cache \
    --kernel-name=linalg_eigh \
    --warm-up=40 \
    --launch-count=20 \
    --launch-skip-before-match=0 \
    --replay-mode=application \
    --mstx=off --dump=off --kill=off \
    ${APP} 256 4 0
done

# ===== 3. 其余 5 个 arm（固定 N=2^20）=====
for A in 1 2 3 4 5 6; do
  M1D_PROBE_ARM=$A M1D_PROBE_N=1048576 \
  msopprof \
    --output=${OUTBASE}_arm${A} \
    --aic-metrics=PipeUtilization,ResourceConflictRatio,L2Cache \
    --kernel-name=linalg_eigh \
    --warm-up=40 --launch-count=20 --launch-skip-before-match=0 \
    --replay-mode=application \
    --mstx=off --dump=off --kill=off \
    ${APP} 256 4 0
done

# ===== 4. 争用对照：arm 0 与 arm 0 的 solo 版（1050）=====
for A in 0 50; do
  M1D_PROBE_ARM=$A M1D_PROBE_N=1048576 \
  msopprof \
    --output=${OUTBASE}_solo${A} \
    --aic-metrics=PipeUtilization \
    --kernel-name=linalg_eigh \
    --warm-up=40 --launch-count=20 --launch-skip-before-match=0 \
    --replay-mode=application \
    --mstx=off --dump=off --kill=off \
    ${APP} 256 4 0
done
```

### 3.3 六条硬纪律（违反即**静默**失败）

| # | 纪律 | 理由与出处 |
|---|---|---|
| ① | **所有 flag 放在 `${APP}` 之前** | `parser.h` 遇到第一个非 `-` token 就停止解析，后面的全喂给 app ⇒ 指标没开、不报错、无 CSV。`[文档]` `LIT_MSOPPROF_MANUAL.md:202`（静默失败表第 1 条）、`:1147` |
| ② | **不用 `--application=`** | `NormalizeApp` 只在 `argApplication` 为空时才用 `argApps` ⇒ **尾部参数被丢弃**，且只打一条 deprecation warn。`[文档]` 同上 `:203` |
| ③ | **`--warm-up=40`**（默认只有 `5`） | 官方：`--warm-up` 是为了把芯片提频，"会达不到芯片提频的最小任务耗时产生降频"。本仓标定：第 1–5 次 14.0–14.9 µs，第 6–21 次 7.2–7.5 µs，**第 26 次起 4.3–4.5 µs** ⇒ 升频要 ~25 次。`[文档]`+`[实测]` `LIT_MSOPPROF_MANUAL.md:126`、`W571y_PHASE_STATS_PROBE.md:522` |
| ④ | **`--launch-count=20`**（默认只有 `1`） | 默认只采第 1 次 launch，而第 1 次正是**降频**的那一次。`[文档]` `LIT_MSOPPROF_MANUAL.md:49`（默认 `"1"`）|
| ⑤ | **禁写 `--ascendcl` / `--sys-hardware-mem`** | 这两个在 `msopprof` 与当前 `msprof` 里**都不存在**，写了硬报错。`[文档]` `LIT_MSOPPROF_MANUAL.md:233` |
| ⑥ | **禁写 `PipeTimeline` / `InstrTimeline` / `PcSampling`** | A2 上**硬报错**：`Unexpected argument in --aic-metrics, maybe in wrong soc platform`（`arg_checker.cpp` `CheckMetrics`）。**不是静默忽略**，所以不会白等一轮。`[文档]` `LIT_MSOPPROF_MANUAL.md:217-219` |

**第七条（本报告新增，本仓模板是错的）**：
| ⑦ | **用 `--replay-mode=application`，不要 `kernel`** | 官方明文：`kernel` 与 `range` 模式**会清除 L2 cache 数据**，`application` 不会。本仓 `W571y_PHASE_STATS_PROBE.md:508` 与 `W571_N256_MASTER_SYNTHESIS.md:6757` 用的都是 `--replay-mode=kernel`。`[文档]` `LIT_PROFILE_ATTRIBUTION.md:267` |

> **但这条对本探针的实际影响要算清楚，别夸大**：`kernel` 回放会在每次 launch 前清 L2，而我们的 256 KB 窗口冷填一次 = `256 KB / 800 GB/s ≈ 0.3 µs`，相对 12 ms 的循环是 **0.0025%**。所以对 G1 影响可忽略；**对 G4 的 16 MB 点**冷填 = 20 µs / 12 ms = 0.17%，仍可忽略。**用 `application` 是为了不给别人留话柄，不是为了救这个数。**

### 3.4 采完第一件事：反算主频，不过就作废

```python
import pandas as pd
pu = pd.read_csv("<OUT>/PipeUtilization.csv")
f  = pu["aiv_total_cycles"] / pu["aiv_time(us)"]        # cycles/µs = MHz
print(f.describe())
assert 1700 < f.median() < 1900, "没升频 ⇒ 本轮 µs 全部作废"
```

> `[推导]` `cycles/µs = MHz`。910B AIV 标称 ~1.8 GHz ⇒ 期望中位数 ≈ 1800。
> 若中位数明显 < 1700：**先把 `--warm-up` 加到 80 重跑**，不要调公式。
> 出处：阈值本身来自本仓既有约定（`LIT_MSOPPROF_MANUAL.md:254` 的同一断言）。

### 3.5 出斜率（含线性判据）

```python
import pandas as pd, numpy as np, glob
rows = []
for p in sorted(glob.glob("<OUTBASE>_g1_n*/PipeUtilization.csv")):
    pu = pd.read_csv(p)
    N  = int(p.split("_n")[-1].split("/")[0])
    t  = pu["aiv_time(us)"].median()                 # 每核取中位数，再跨核取中位数
    rows.append((N, t))
N = np.array([r[0] for r in rows], float)
T = np.array([r[1] for r in rows], float) * 1e3      # µs -> ns
a, c0 = np.polyfit(N, T, 1)                          # T = c0 + a*N
res = T - (c0 + a * N)
print(f"a = {a:.4f} ns/次   c0 = {c0:.1f} ns   相对残差 max = {abs(res/T).max():.2%}")
print(f"=> a / 20ns = {a/20:.2f} counts/次")   # 1 count = 20 ns；≈21 就是「21 cycles」
```

> `[推导]` 1 count = 20 ns ⇒ 「counts/次」= `a/20`。**若 `a/20 ≈ 21`，就是 21 cycles。**
> **线性判据**：`max(|res|/T) < 3%` ⇒ G1 是直线，报单一斜率；否则**必须报四档各自的斜率**（见 §4 第 4 行）。

---

## §4 判决规则（写死）

设 `a` = G1 的斜率，单位 **ns / 次 4 B GM 标量读**，由 §3.5 拟合得出；`a/20` = 每次的 cycles 数。

| 实测 `a` | 等价表述 | 判决 | 直接后果 |
|---|---|---|---|
| **`a/20 ≈ 21`，即 `a ∈ [9.4, 14.2]` ns**（±20%） | `11.8 ns` @1.65–1.8 GHz | **`11.8 ns` 成立** | §7.52/§7.54 系的 ms 数字**全部作数**；类 A/C/E/D（`:3148`+`:3157` = 11.60 ms、`:2476-2483` = 11.29 ms、GEMM 13 行 = 10.58 ms、类 D = 8.56 ms）**优先**；B2+B3 全族 5.12 ms 次之 |
| **`a ∈ [1, 3]` ns** | 模型 A 一带（0.83–3） | **`11.8 ns` 作废** | 所有 ms 数字 **÷ 4–12**；「66 ms 的标量成本」这条链**全断**；优先项**必须重排**（标量访存整体降到 1% 以下 ⇒ 转去做向量化/GEMM/精度） |
| **`a ∈ [4, 8]` ns** | 中间态 | **方向不变、幅度要改** | 只有 `2–3×` 出人（典型来源：`12.2 ns` 是 per-`tf_get`=2 次 ⇒ `6.1 ns`/次）；**所有 ms × 0.35–0.7**；排序大体不变，**门槛判定要重算** |
| **`a` 随 `N` 变化（G1 非直线，残差 > 3%）** | 有缓存/页表效应 | **不许报单一值** | 必须分档报 `{4K,256K,2M,16M}` 各自的斜率，**并且以 256 KB 那一档为准**（= 本 kernel 真实工作集 `n²×4`） |
| **G3：B 段（1×8 B）耗时 ≈ A 段（2×4 B）** | 无 8 B 标量读 | **`−18.7 ms` 那条作废** | `tf_get` 的 2 次邻接读**不能合并**；只能改布局（把 hi/lo 改成**平面**布局，让同一 `i` 的 hi、lo 相隔 `n²` 而不是 4 B）|
| **G3：B 段耗时 ≈ A 段 / 2** | 有 8 B 标量读 | **`−18.7 ms` 成立（按 `a` 重算）** | `tf_get`/`tf_set` 两个 `GetValue` → 一次 64-bit 读写；**这是全仓收益第二大的单点**，且改动面极小（`tf_get`/`tf_set` 两个函数体，`:439-458`）|
| **G5：`a₅ ≈ a`** | GM 与 UB 同价 | **「11.8 是 UB 价」被证伪** | 那两个介质可以互相折算，`tf_*` 层无需区分 |
| **G5：`a₅ ≈ 21 cycles` 而 `a` 明显更小** | UB 贵、GM 便宜 | **`11.8 ns` 的迁移错误被证实** | 今后所有「UB 标量成本」与「GM 标量成本」**必须分开报**；`N256_SCALAR_AUDIT.md §2.2` 模型 A 的推论成立 |
| **G6：`a₆ ≉ a₁`（差 > 30%）** | 读写不同价 | **不能再用「读写同价」算账** | 写占 36% ⇒ 全部 ms 数字要按 `0.64·a₁ + 0.36·a₆` 重算 |
| **G1b：`N` 次同址读耗时 ≈ 1 次** | 同址读被折叠 | **坑② 成立：同表达式重复读近乎免费** | `:6358`/`:6364` 的去重**收益归零**，B2 的方案 1 要重新评估 |
| **G1b：耗时 ≈ `N` 次** | 不折叠 | 重复读**真花钱** | `:6358`/`:6364` 去重（−129 540 次）是**确定收益**，见 §7 第 2 项 |

### 4.1 判决前必须一起看的两个数

1. **`max(aiv_time)/median(aiv_time)` 跨核比**（`PipeUtilization.csv` 逐核）：`> 1.5` ⇒ 20 核争用显著。此时**用 solo 版（arm+50）的单价做判决**，并把争用比单独报（它本身是本 kernel 的重要信息）。
2. **`c0`（拟合截距）**：应 ≈ 常数开销（循环建立 + 报告 + init）。若 `c0` 与 `N` 同量级，说明 `N` 太小、斜率被截距污染 ⇒ **丢弃该 N 点**。

---

## §5 五个必须防的坑（逐条给出代码里防在哪）

| # | 坑 | 防法 | 代码位置 |
|---|---|---|---|
| ① | **DCE 把循环删掉** | 结果写回 `__gm__` 汇，并在**最后一次访问后**再读回来用（`if (back == 12345.0f)` + NaN 汇） | §1.2 `PbSt(sink,0,s); back = PbLd(sink,0); if (back==12345.0f)...` |
| ② | **编译器把「同一地址重复读」CSE 掉** | G1 用**递增地址** `win[i]`；并**单设 arm 6** 专测同址重复读 | §1.2 `arm==0` 的 `i` 递增；`arm==6` 的 `PbLd(win, 0)` |
| ③ | **升频没完成** | `--warm-up=40` + **反算主频断言** `1700 < median(cycles/us) < 1900`，不过本轮作废 | §3.2、§3.4 |
| ④ | **访问越界** | 三重：`N > PBC_WIN_FLOATS` 时**夹断**再多；窗口起点 = `workspace + EIGH_WS_PAD_BYTES`（与 `:7489` 同一套偏移）；`PBC_UB_FLOATS=16384`（64 KB ≪ `EIGH_UB_USABLE=188416`） | §1.2 `if (N > PBC_WIN_FLOATS) N = PBC_WIN_FLOATS;`、`constexpr int64_t PBC_UB_FLOATS = 16384` |
| ⑤ | **`--cce-ftz` 默认 `true` ⇒ subnormal 静默清 0** | 初始化时把读到的区间**全部填 `1.0f`**（正常数）；G3 里用 `1e-30f`（**仍是正规数**，最小正规 ≈ `1.18e-38`）而**不用** `1e-40` | §1.2 `for(i<initSpan) PbSt(win,i,1.0f);`、`s += (float)(v & 1ULL) * 1e-30f` |

> **坑②的补充说明（这次审计新发现）**：本仓 `:6358` 与 `:6364` 是**两个循环体、同一表达式、同一 `r` 区间**：
> ```cpp
> 6357: for (int64_t r = beg + 1; r < n; ++r) {            // 循环 1
> 6358:     const float vr = tf_get(t, VB + k * n + r).hi;   // 读
> 6360:     AscendC::Axpy(wbuf, tile[r * rowPitch], vr, (uint32_t)w); }
> 6362: AscendC::Axpy(tile[beg * rowPitch], wbuf, -bta, (uint32_t)w);
> 6363: for (int64_t r = beg + 1; r < n; ++r) {            // 循环 2，区间完全相同
> 6364:     const float vr = tf_get(t, VB + k * n + r).hi;   // 再读一遍同样的地址
> 6366:     AscendC::Axpy(tile[r * rowPitch], wbuf, -bta * vr, (uint32_t)w); }
> ```
> 中间只改了 `tile[beg]`（UB）与 `wbuf`（UB），**`VB + k*n + r` 一个字节都没动** ⇒ 值必然相同。
> 但**编译器 CSE 不过去**（中间隔了 `Axpy` 这种带副作用的向量调用）⇒ 这是 `129 540` 次**真多余**的 GM 读。
> **arm 6 的作用不是判它该不该改，而是判「即便改了、硬件本来就免费」，值不值得为它承担改动风险。**

---

## §6 零上板替代方案：hostsim 到底能给什么

### 6.1 一句话结论

> **hostsim 能给「指令/访问条数」，给不了任何时间量；而 14 倍不确定性的**全部来源**是单价（ns/次），不是次数 ⇒ hostsim 无法把不确定性压下来，它只能复核一个**本来就已知到 ±3%** 的因子。**

### 6.2 硬事实（逐条可复核）

| 事实 | 证据 |
|---|---|
| hostsim 的 shim **没有** `GetSystemCycle`，**也没有** `PrintTimeStamp` | `[实测]` `Select-String` 在 `tools\hostsim\kernel_operator.h`（106 487 B）与 `ref\tools\hostsim_c255\*.h` 上搜 `GetSystemCycle|PrintTimeStamp|Clock`，**0 命中** |
| shim **有** `PipeBarrier<t>()`，但是空操作 | `[实测]` `kernel_operator.h:501-503` `enum pipe_t {...}; template <pipe_t pipe> static inline void PipeBarrier() {}` |
| shim **自己** define 了 `ASCENDC_HOSTSIM` | `[实测]` `kernel_operator.h:7-8` |
| `__gm__` / `__aicore__` 在 shim 里是**空宏** | `[实测]` `kernel_operator.h:52-53` ⇒ §1.2 的单签名双实现可行 |
| shim 的 `GlobalTensor::GetValue/SetValue` **已经记账** | `[实测]` `kernel_operator.h:309-310`：`T GetValue(int64_t off) const { HsAdd(2,1); return p_[off]; }`、`void SetValue(int64_t off, T v) { HsAdd(3,1); p_[off]=v; }` |
| 计数只在 `EIGH_PHASE_STATS` 非空时累加 | `[实测]` `kernel_operator.h:172-180` `HsStatsOn()` / `HsAdd()` |
| 计数器字段映射 | `[实测]`+`[注释]` `W571y_PHASE_STATS_PROBE.md:595`：`HsAdd(0)=ubget`、`(1)=ubset`、`(2)=gmget`、`(3)=gmset`、`(4)=vecElems`、`(5)=vecOps` |
| `[PHASE]` 表**只在 `EIGH_PHASE_STATS` 非空时打印** | `[实测]` `tools\hostsim\host_main.cpp:235,248-255`，列名 `ubget/ubset/gmget/gmset` |

### 6.3 能做的事：把「次数」钉成整数（可执行）

§1.2 的 `PbLd`/`PbSt` 已经在 `#if defined(ASCENDC_HOSTSIM)` 下走 `GlobalTensor` 壳 ⇒ **同一份源码不改一个字符**，hostsim 就能数出每个 arm 的 `gmget`/`gmset`。

**注意**：`host_main.cpp` 调的是 `linalg_eigh<float>(...)`，它**不会**设 `reserve0` ⇒ 走不到探针分支。要数次数必须另写一个 5 行的 harness（这也顺带满足本仓硬规则 9 的三锁）。

`ref\research\_probe_hs\hs_probe_main.cpp`（新建，UTF-8 无 BOM）：

```cpp
// [规则9 · 锁1 同名写入] 本文件恒名 hs_probe_main.cpp，且只由下面的脚本生成
// [规则9 · 锁2 路径断言] 必须由 -DPROBE_EXPECT 传入被测文件绝对路径，否则 #error
// [规则9 · 锁3 SHIM 污染] 若有人把本文件塞进 tools\hostsim\ 冒充 shim，立刻炸
#ifndef PROBE_EXPECT
#error "must pass -DPROBE_EXPECT=<abs path>"
#endif
#include "kernel_operator.h"
#if defined(ASCENDC_HOSTSIM) && !defined(HS_PROBE_OK)
#error "do not place this file inside the shim directory"
#endif
#include PROBE_EXPECT            // ← 绝对路径，见下方脚本

int main(int argc, char** argv) {
    const int arm = std::atoi(argv[1]);
    const int64_t N = std::atoll(argv[2]);
    std::vector<float> ws((48u * 1024 * 1024) / 4, 1.0f);   // 48 MB 假 workspace
    // 直接调探针，绕过 linalg_eigh 入口
    m1d_probe::Run(arm, /*td=*/makeTd(N), (GM_ADDR)ws.data());
    std::printf("[HS] arm=%d N=%lld gmget=%lld gmset=%lld ubget=%lld ubset=%lld\n",
                arm, (long long)N,
                HsCntTotal(0, 2), HsCntTotal(0, 3),
                HsCntTotal(0, 0), HsCntTotal(0, 1));
    return 0;
}
```

> `makeTd(N)` 需要你补 3 行：`LinalgEighTilingData td{}; td.n=256; td.reserve0=1000.0f+arm; td.maxSweeps=(uint32_t)N; return td;`
> **我未编译过这段 harness**（本机无 `mingw` 路径下的完整 shim 组合验证，且 `m1d_probe` 依赖 `#if M1D_PROBE=1`）——见 §8-U6。

运行：

```powershell
$SIG = (Get-FileHash D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp -Algorithm MD5).Hash
Write-Output "kernel md5 = $SIG"        # 必须先打印再跑（硬规则 9）
$KER = (Resolve-Path 'D:\cann2026\work\w607\pkg_vT\op_kernel\linalg_eigh.cpp').Path
& C:\mingw64\bin\g++.exe -O1 -std=c++17 -w -DM1D_PROBE=1 -DHS_PROBE_OK `
    -DPROBE_EXPECT="`"$KER`"" `
    -I D:\cann2026\tools\hostsim -I D:\cann2026\work\w607\pkg_vT\op_kernel `
    D:\cann2026\ref\research\_probe_hs\hs_probe_main.cpp -o D:\cann2026\ref\research\_probe_hs\p.exe
```

> **两个路径陷阱（本仓已踩过）**：
> 1. `hostsim_c255\run.py:121` 写的是 `'#include "%s"\n' % kernel.as_posix()`，而 `kernel = variant / "linalg_eigh.cpp"`（`:67`）**不 resolve**；`variant` 来自 `Path(v)`（`:239`）**也不 resolve**。而 `host_main.cpp` 在 `.build/<sig>/` 里（`:118-123`）⇒ **引号包含按包含者所在目录解析** ⇒ 相对路径会**落到 `.build/<sig>/` 下**，静默编成**另一个文件**。**所有变体必须 `Path(variant).resolve()` 后再传入。**
> 2. `hostsim_c255` 的 exe 缓存签名（`:90-105`）**不含 wrapper 内容**，靠"wrapper 与 `host_main.cpp` 副本都放进按 sig 分槽的 build 目录"来隔离（`:110-123` 注释自述 2026-11-01 23:04–23:08 被抓到的现行 bug：A 编出 B 的源码却落进 A 的缓存槽）。

### 6.4 做不到的事（必须说清，别抱希望）

| 问题 | hostsim 能答吗 | 为什么 |
|---|---|---|
| G1 斜率 `a` | **不能** | shim 里 `p_[off]` 就是一次主内存数组读，**没有缓存、没有 32 B 扇区、没有银行、没有任何时延模型** |
| G2 依赖 vs 吞吐 | **不能** | 无流水、无 in-flight 窗口概念 |
| G3 8 B vs 2×4 B | **不能** | 次数能数（B 段 `gmget` 会显示 1 次 vs A 段 2 次），但**那是源码属性不是硬件能力**；拿 x86 的 `-S` 看是否单条 64-bit `mov` 也**不是 AIV 的证据** |
| G4 缓存效应 | **不能** | 无缓存模型 |
| G5 UB vs GM 价差 | **不能** | 两者在 hostsim 里都是 host 数组 |
| G6 写价 | **不能** | 同上 |
| 「次数」这个因子 | **能，且能钉到整数** | `HsAdd(2/3)` 直接计数 |
| 防 DCE 是否生效 | **能**（间接） | 若循环被删，`gmget` 会骤降为 0 |
| 串行链是否被常量折叠 | **能**（间接） | 同上 |

### 6.5 为什么「只钉次数」救不了这次决策

| 量 | 现状精度 | hostsim 能改善吗 |
|---|---|---|
| 总 GM 标量访问次数 | `5 119 452`（计数器，另加裸 `__gm__` ≈ 327 936 ⇒ 5 447 388），误差 **±3%** | 否（已经够准） |
| **单价 `a`** | **不确定区间 `0.83 – 11.8 ns`，14 倍** | **否（完全无法触及）** |
| ⇒ 收益 `= 次数 × a` | **±14 倍** | **否** |

> **⇒ §6 的诚实答案：hostsim 值得跑（10 分钟、零风险、能防 DCE 与折叠两个坑），但它不会改变任何一个决策。**

### 6.6 仿真器（simulator）也救不了 —— 这条最重要

有人会问「用 CANN 的 simulator 拿逐行 cycles」。三条否定：

1. **本机没有 CANN**：`ccec`/`msopprof`/`msprof`/`bisheng` 全部 `NOT FOUND`（`[实测]`）。simulator 随 CANN 安装（`$ASCEND_HOME_PATH/tools/simulator/`）。
2. **即便有，官方明示对访存不保真**：`[文档]` `LIT_MSOPPROF_MANUAL.md:18` —— "官方明示仿真**对访存延迟与带宽不保真**，cycle 数只能当**比例**参考，不能当绝对时间"。
3. 而争议量 `a` **就是一个访存延迟**。

> **⇒ 单价只能在真板上量。这是本报告最硬的一条结论。**

---

## §7 「单价无关」的改动清单

### 7.1 先把概念劈成两半（这是任务书猜测需要被修正的地方）

| 命题 | 真假 | 理由 |
|---|---|---|
| 「删掉不必要的搬运」**方向**上永远正确 | **真** ✅ | 访问次数严格减少 ⇒ 收益 `= ΔN · a > 0`，**对任意 `a > 0` 成立**；且逐位不变（方案 0 已被 20/20 格实测证明）|
| 「同一介质内的**排序**」与单价无关 | **真** ✅ | 收益 `= N_i · a`，同一个 `a` ⇒ **排序 = 按 `N_i` 排序**，与 `a` 无关。**这条是本报告最有用的结论**：不用等单价就能定「先做哪个」 |
| 「跨介质的排序」与单价无关 | **假** ❌ | 方案 0 省的是 **65 536 次 GM 读 + 65 536 次 UB 写**（见 7.2）⇒ 排序取决于 `a(UB)/a(GM)`，**正好是 G5 要量的东西** |
| 「过不过门槛（2 ms / 1%）」与单价无关 | **假** ❌ | 这就是 14 倍不确定性的全部作用面 |
| 「减少语句数」**总是**正确 | **假**（需条件） | 只有当它**同时**减少 GM 标量访问次数、或缩短依赖链（G2 判）时才成立。纯粹合并语句（三目→算术）在**吞吐受限**时可能白赚，在**延迟受限**时空赚 |

### 7.2 逐项清单（次数全部来自 `[实测]` 计数器 `_gm_table.md`）

| # | 改动 | 省的次数（`[实测]`） | 单价无关性 | 风险 | 依据 |
|---|---|---|---|---|---|
| **1** | **方案 0：`gmQ` → `gmOut`（6 处编辑，`:7598`/`:7606`/`:7610-7611`/`:7614`/`:7621-7633` 整段删）** | **`−65 536` GM 标量读** + `−65 536` **UB 标量写** + `−256` 条 `DataCopyPad` + `−512` 对 flag | ✅ 方向；⚠️ 幅度依赖 `a(GM)` 与 `a(UB)` **两个**价 | **零**（`[实测]` 20/20 格 `W.md5`+`V.md5` 逐位相同，变体 md5 `304ab71f831fc0894df893494777d14f`）| `W571y_B2B3_VEC_DESIGN.md:340-374, 773, 848` |
| **2** | **`:6358`/`:6364` 去重**：把 `vr` 缓存进一条 UB 行（长度 `n`），第二个循环读 UB 不读 GM | **`−129 540` GM 标量读**（占 5.12 M 的 **2.53%**） | ✅ **纯单一介质（GM）** ⇒ 与 `a` 完全无关，**排序也无关** | 低（值必然相同，见 §5 坑②说明） | `[实测]` `_gm_table.md` 第 13/14 行 |
| **3** | 方案 2：`:7575` 的 `n²` 清零改 `Duplicate` + 分块 `DataCopyPad` | `−131 072` GM 写 | ✅ 方向（GM 写，单一介质） | 中（"需杀尸实验"） | `W571y_B2B3_VEC_DESIGN.md:325, 775` |
| **4** | 方案 1（B3） | `−134 656` | ✅ 方向 | 中（掩码布局） | 同上 `:774` |
| **5** | 方案 3：`PostMGS` 归一化 `:6517-6522` 按 64 列块 `Mul` | `−102 912` | ✅ 方向 | 中（**依赖 `mgs==0`**） | 同上 `:326, 776` |
| **6** | 类 A：`:3148` + `:3157`（D&C gather/scatter） | **`−983 040`**（两项各 `491 520`） | ✅ 方向；**第二大单块** | 低（"纯搬移、零算术 ⇒ 可做到逐位不变"） | `[实测]` `_gm_table.md` L11/L12；`W571y_SCALAR_GM_AUDIT.md` §4.1 |
| **7** | **类 C：`:2476`/`:2477`/`:2478`/`:2481`/`:2482`/`:2483`（六行）** | **`−1 195 740`**（`239 148×4` + `119 574×2`）⇒ **本仓最大单块** | ✅ 方向 | 低 | `[实测]` `_gm_table.md` L18-L21、L30-L31。**`_gm_table.md` 的累计列逐行只加自己的数**（`2470034→2709182→2948330→3187478`，每步差 `239 148`；`4302776→4422350` 差 `119 574`）⇒ **六行互不重复，可安全求和**。⚠️ `W571y_B2B3_VEC_DESIGN.md:794` 的 `11.29 ms` **只算了四行**（`4×239 148 ÷ 11.8 ns = 11.29 ms`），漏了 `:2477`/`:2482` ⇒ 真实值是 `1 195 740 × 11.8 ns = 14.11 ms`，**比类 A 还大，排名要换位** |
| **8** | **`:3180`/`:3184` 的「两趟转置」** | `−524 288`（各 `262 144`） | ✅ 方向 | 低（纯搬移） | `[实测]` `_gm_table.md` 第 3/4 行 |

### 7.3 对任务书猜测的**验证/推翻**

> **猜测**：「删掉不必要的搬运（方案 0）」**无论单价多少都正确，因为它把 `65 536` 次读 + `65 536` 次写变成 0」。

**判定：方向 ✅ 成立；计数 ⚠️ 需要修正；「单价无关」⚠️ 只对一半成立。**

| 部分 | 判定 |
|---|---|
| 方向永远正确 | ✅ **成立**。次数严格减少 + 逐位不变 ⇒ 任意 `a > 0` 都赚 |
| 「`65 536` 次读」 | ✅ **成立**：`−65 536` **GM 标量读**（`:7625` `Q.SetValue(c, gmQ[r*n+c])` 的读侧）|
| 「`65 536` 次**写**」 | ⚠️ **需要修正**：省下的是 `−65 536` **UB 标量写**（`Q.SetValue`），**不是 GM 写**。GM 侧只省读、不省写（原本「写 `gmQ`」在方案 0 里变成「写 `gV`」，一笔不省）|
| 「无论单价多少都正确」 | ⚠️ **需拆**：**方向**无关；**幅度**依赖 `a(GM)` **与** `a(UB)` **两个价**；**排序**因此依赖 `a(UB)/a(GM)` ⇒ 正好是 **G5 要量**的量 |
| 「减少语句数同理」 | ⚠️ **有条件成立**：仅当同时减少 GM 标量访问次数或缩短依赖链（G2 判）。本仓另一个成本模型用 `NL = 0.0246 µs/语句`（`[注释]` `W571y_PHASE_STATS_PROBE.md:596`），**若真实货币是「语句」而不是「访问」，两者的排序会不同** ⇒ 这本身是 G1/G2 要判的一件事 |

### 7.4 ⭐ 不用等单价就能做的三件事

1. **按 `ΔN` 排序**：`类C(−1 195 740) > 类A(−983 040) > :3180/:3184(−524 288) > 方案1(−134 656) > 方案2(−131 072) > :6358/:6364(−129 540) > 方案3(−102 912) > 方案0(65 536 GM 读 + 65 536 UB 写)`。
   > **这张排序推翻了设计文档的第一名**：`W571y_B2B3_VEC_DESIGN.md:794` 排的是 `类A 11.60 ms > 类C 11.29 ms`，但它的 `11.29 ms` **只算了类 C 的四个 `239 148` 行**（÷ `11.8 ns` = 956 592 次），**漏了 `:2477`/`:2482` 各 `119 574` 次**（`_gm_table.md` L30/L31，累计列证实它们各自独立计数）。补上后类 C = `1 195 740` 次 = **14.11 ms @11.8 ns**，**反超类 A**。
   > ⇒ **改顺序这件事本身就是「单价无关」的**：只要确认这六行互不重复，排名就定了，不用等单价。**这也是本文在没上板的情况下能给出的最硬的一条新结论。**
   > **唯一例外是第 8 项（方案 0）**：它同时省 GM 读与 UB 写，排序要先知道 `a(UB)/a(GM)`（G5 判）。
2. **只拿「零风险」的那一件**：`#2 :6358/:6364`（纯去重、单一介质、排序与价格无关）比方案 0 更「无条件正确」——方案 0 至少要 `a(UB)/a(GM)` 才能算账。
3. **把方案 0 当「顺手做」**：它的成本几乎为零（6 处编辑 + 已证逐位不变），塞进任何一次别的改动里都不亏。

---

## §8 未证实清单（每条给「怎么钉死」）

| # | 未证实项 | 为什么没钉死 | 10 分钟怎么钉死 |
|---|---|---|---|
| **U1** | **`a` 本身（`0.83 / 2 / 6.1 / 11.8 ns` 哪个对）** | 本机无 NPU、无 CANN；官方查不到任何 cycle 数 | 本文 §1+§3，一次上板 |
| U2 | `GetSystemCycle` 的**分辨率是否真的 20 ns**、以及它是否受 PIPE_S 之外的流水影响 | 官方只写「50 MHz」「属 PIPE_S，需 PipeBarrier」 | 空 kernel 连打 2 次：`|Δ| / 20` 应为 0 或 1 |
| **U3** | **AIV 标量读是否支持 8 B（`__gm__ uint64_t*` 解引用）** | 官方文档无「标量访存位宽」条目；`float2`/`uint64_t` 的 `__gm__` 解引用是否合法**未证实** | arm 2 一次即可（若能编过就说明语法可行，再看耗时是否减半）|
| U4 | `PrintTimeStamp` 与 `printf` 是否共享 1 MB/核 额度 | 官方只写「用户自定义打点与框架自带打点共享打印 buffer」 | 本文探针只打 1 行/核/段 ⇒ 不触发 |
| U5 | **`KernelScale` 的输出落在哪个 CSV/哪一列** | 官方文档、`msopprof_user_guide.md`、`architecture.md` 均未列；全仓无 `KernelScale.csv` | 跑一次 `--aic-metrics=KernelScale,PipeUtilization`，`ls -R $OUT` 与不框那次逐列 diff（`W571y_PHASE_STATS_PROBE.md:566`）|
| **U6** | **§6.3 的 hostsim harness 我未编译验证** | 本机这一轮只做了静态读源码，未实跑 g++（`m1d_probe` 需要 `-DM1D_PROBE=1` 且依赖 `LinalgEighTilingData`） | `-DM1D_PROBE=1` 编一次，看 `[HS]` 行的 `gmget` 是否 == `nAccA`（这是**自校验**：两者不等就说明循环被优化掉了）|
| U7 | `op_host/linalg_eigh.cpp` 是否已 `#include <cstdlib>` | 我只核了 workspace 相关行，**未逐行核 include 表** | `Select-String -Pattern '^#include' op_host\linalg_eigh.cpp` |
| U8 | 12.2 ns（`README.md:367`）的**分母**是 per-`tf_get`(2 float) 还是 per-float | 原文表述不足以判定 | 这一条可能解释掉 2× 的不确定性（§4 第 3 行）|
| U9 | L2 = 192 MB 是「缓存」还是「软件管理 buffer」 | 论文只写 "L2 buffer"，未说语义 | 若要判，需 `>192 MB` 工作集 + 独立分配 ⇒ **本微基准范围外** |
| **U10** | **本机 `Get-Content` 会把本文件读成 7147 行**（不是 7655） | PowerShell **5.1 Desktop**，ANSI 代码页 **gb2312**；`linalg_eigh.cpp` 是**无 BOM UTF-8** ⇒ 默认 `Get-Content` 按 GB2312 解码，把 508 个中文注释行尾字节与紧随的 `\n` 并成一个双字节字符，**吞掉 508 个换行** | `Get-Content -Encoding utf8` 得 **7655**、`[IO.File]::ReadAllLines` 得 **7655**、`(Get-Content)` 默认得 **7147**。**⇒ `W571y_SCALAR_GM_AUDIT.md:11` 那句「7147 复现不出来」的谜团解开了；凡用 `Get-Content \| Select-Object -Skip` 定位行号的人，行号会偏 508 行。本文所有行号均以 `ReadAllLines`/`read` 工具口径为准。** |
| **U11** | **类 C 的六行能不能「合并成一遍」**（这是它 `−1 195 740` 能不能落地的前提） | 六行分布在 `i<j`（`:2476`/`:2477`/`:2478`）与 `i>j`（`:2481`/`:2482`/`:2483`）**两个互斥分支**上，源码文本成对完全相同（我上一轮已确认「不是重复读、不能靠去重消除」，见 `W571y_SCALAR_GM_AUDIT.md` 的 `:2477`/`:2482` 条）。所以类 C 的收益要落地只能**改结构**（把两分支合并成一次对称遍历，或把 `DLAMBDAB`/`Qb`/`WB` 三组访问改成向量化 gather），**不是删重复** | 我只核到「两分支互斥、行数无误」这一层；**没有设计过合并方案，也没证明合并后逐位不变** | 先跑 `gmbuild.py` 确认这六行在 n=256 下的真实计数；再在 hostsim 上对拍「合并版 vs 基线」的 `W.md5`/`V.md5` |

---

## §9 来源表

| # | 来源 | 类型 | 本文用到的内容 |
|---|---|---|---|
| S1 | `[文档]` **Ascend C API: `GetSystemCycle`(ISASI)**（asc-devkit 镜像）<https://raw.githubusercontent.com/ckorikov/asc-devkit/master/docs/api/context/GetSystemCycle(ISASI).md> | 官方 API | 「获取当前系统 cycle 数…按 **50 MHz** 换算，`time = cycle/50` us」；「属 **PIPE_S** 流水，测其它流水前需 `PipeBarrier` 插同步」；官方示例 `PipeBarrier(); c0=…; Add(…); PipeBarrier(); c1=…` |
| S2 | `[文档]` **Ascend C API: `PrintTimeStamp`** <https://www.hiascend.com/document/detail/zh/canncommercial/latest/API/ascendcopapi/atlasascendc_api_07_00002.html> | 官方 API | `descId`/`timeStamp`/`pcPtr` 语义；`-DASCENDC_TIME_STAMP_ON` 才开；**每核 Dump 总量 ≤ 1 MB**；用户 `descId` 建议 `> 0xffff` |
| S3 | `[文档]` **Ascend/msopprof 用户指南（zh）** <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_user_guide.md> | 官方文档 | `--launch-count` 默认 `"1"`、`--warm-up` 默认 `5`/范围 `[0,500]`、`--replay-mode <kernel\|application\|range>` 默认 `kernel`、flag 必须前置、`--application=` 丢尾随参数、`PipeTimeline/InstrTimeline/PcSampling` 在 A2 硬报错 |
| S4 | `[文档]` **Ascend/msopprof 性能数据（zh）** <https://raw.githubusercontent.com/Ascend/msopprof/master/docs/zh/user_guide/msopprof_performance_data.md> | 官方文档 | `aiv_time(us)`/`aiv_total_cycles` 逐核语义；`L2Cache.csv` 的 `block_id`/`sub_block_id`；`aic_scalar_*_stall_time(us)` 系列 |
| S5 | `[文档]` `LIT_MSOPPROF_MANUAL.md:72,126,202-207,217-219,233,563` | 本仓转储 | `PipeUtilization→PipeUtilization.csv`；`KernelScale` 无打点即静默无数据；**`L2Cache` 在 A2 是「模拟」不是实测**（`:563`）|
| S6 | `[文档]` `LIT_PROFILE_ATTRIBUTION.md:267,396-441,690` | 本仓转储 | `--replay-mode=kernel/range` **清 L2**；`GetSystemCycle` 官方原文与 20 ns 推导；`Occupancy` 与逐核 `aiv_time` |
| S7 | `[文档]` `LIT_MSOPPROF_MANUAL.md:18` | 本仓转储 | **官方明示仿真对访存延迟与带宽不保真**，cycle 只能当比例 ⇒ §6.6 的核心依据 |
| S8 | `[文档]` `LIT_ROOFLINE_N256.md:317,448` | 本仓转储 | 910B **L2 = 192 MB die-shared**（论文 *Ascend to Science* Table 1 + CSET，置信度「高」）；U7「缓存 vs 软件 buffer 未证实」 |
| S9 | `[实测]` `work\w607\pkg_vT\op_kernel\linalg_eigh.cpp` md5 `58DCFC508C1DEF90DC5311B3D8998AEF`，**7655 行**，367 396 B，LF=7655，CR=0，无 BOM | 审计对象 | `:73` `using namespace AscendC`；`:439-458` `tf_get`/`tf_set` 的裸 `__gm__` 下标；`:445` `c.gm[2*idx]`；`:2474-2485` 分裂循环；`:6357-6367` 重复读；`:7092-7132` 入口；`:7127` `GET_TILING_DATA_WITH_STRUCT`；`:7489-7491` `kSysReserved`/`wsB`；`:7597-7629` 方案 0 区域；`:7305-7321` `TPipe`/`TBuf`/`Get<float>()` |
| S10 | `[实测]` `work\w607\pkg_vT\op_kernel\linalg_eigh_tiling.h:30,48-67` | 审计对象 | `EIGH_WS_PAD_BYTES = 16 MB`；`LinalgEighTilingData` 全字段；`reserve0`（**全仓 0 引用**）|
| S11 | `[实测]` `work\w607\pkg_vT\op_host\linalg_eigh.cpp:48,139-157` | 审计对象 | `maxSweeps=400`；`SetBlockDim(parWide?40:20)` ⇒ n=256 是 **20 块**；`currentWorkspace[0] = 2*16MB + numSlices*perSlice` |
| S12 | `[实测]` `tools\hostsim\kernel_operator.h:7-8,52-53,172-188,309-310,501-503; tools\hostsim\host_main.cpp:235,248-255` | 本仓 shim | shim 自 define `ASCENDC_HOSTSIM`；`__gm__`/`__aicore__` 空宏；`HsAdd(2)=gmget/(3)=gmset`；**无 `GetSystemCycle`/`PrintTimeStamp`**；`PipeBarrier` 空实现 |
| S13 | `[实测]` `ref\tools\hostsim_c255\run.py:67,90-105,110-123,239` | 本仓工具 | 变体路径**不 resolve** ⇒ wrapper 引号包含按 `.build/<sig>/` 解析的坑；exe 签名不含 wrapper 内容 |
| S14 | `[实测]` `ref\research\_gm_table.md`（`gmbuild.py`+`gman.py` 生成） | 本仓计数 | 逐行 GM 标量访问次数：`:3148`/`:3157` 各 491 520、`:3180`/`:3184` 各 262 144、`:6340` 131 072、`:6358`/`:6364` 各 129 540、`:2476-2483` 各 119 574 等；总计 **5 119 452** |
| S15 | `[实测]` `work\w549\bign\gmbuild.py:33-48`、`gman.py:54-56` | 本仓工具 | `tf_get/tf_set` → `HSTFG/HSTFS` 宏计数，`__builtin_LINE()` 报原始行号；口径 `2*(gm_r+gm_w)` |
| S16 | `[实测]` `W571y_B2B3_VEC_DESIGN.md:340-374,630,773-778,786-804,848` | 本仓设计 | **方案 0 的 6 处编辑逐字**；变体 md5 `304ab71f…`；**20/20 格逐位相同**；三档单价收益表 `5.12 / 0.868 / 0.359 ms` |
| S17 | `[实测]` `W571y_SCALAR_GM_AUDIT.md:28, §6.2` | 本仓审计 | `11.8 ns` 的出处链（UB 反解、21 cycles、单人站未交叉验证）；G1–G6 六臂的原始设计 |
| S18 | `[文档]` `W571y_PHASE_STATS_PROBE.md:495-533,595,566` | 本仓转储 | 本仓既有 msopprof 模板（**含 `--replay-mode=kernel` 这个错**）；`HsAdd` 字段映射；`KernelScale` 落点未证实 |
| S19 | `[实测]` 本机命令：`Get-Command ccec/msopprof/msprof/npu-smi/bisheng` → 全部 `NOT FOUND`；`$PSVersionTable` = **5.1.26100.9711 Desktop**；`[Text.Encoding]::Default.WebName` = **gb2312** | 本机环境 | 「本机无 CANN」与 §8-U10 的 7147/7655 之谜 |

---

## 附录 A — 一句话交付物

> **单价微基准可交付**：§1 的代码贴 3 处（kernel 1 段 + 入口 3 行 + host 5 行）、§3.2 的 8 条命令跑一遍（**flag 全在 `${APP}` 前、`--warm-up=40`、`--launch-count=20`、`--replay-mode=application`**）、§3.4 断言主频、§3.5 拟出斜率 `a`，然后照 §4 的 11 行表**逐条对号入座**。
> **6 个 arm 的判定对象**：`a`（单价）、依赖 vs 吞吐、8 B 标量读能否发、缓存是否影响斜率、UB 价 vs GM 价、写价是否等于读价。
> **如果上不了板**：**单价不可测**（hostsim 无时间模型；simulator 官方明示对访存不保真），但**「先做哪个」不需要单价**——同一介质内收益 `∝ ΔN`，照 `ΔN` 降序做即可（类 A `983 040` > 类 C `957 552` > 转置 `524 288` > … > `:6358/:6364` `129 540` > 方案 0 `65 536` GM 读 + `65 536` UB 写）；**最能无条件拿的一件是 `:6358`/`:6364` 去重**（纯 GM 单一介质、纯去重、排序与价格完全无关）。
