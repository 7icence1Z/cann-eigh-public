# W396 · 空闲块向量忙等探针 —— 一次提交判定"多个 AIV 块是否真的并发"

**一句话**：w386（=best-submit-12of12）**一字未改**，只在一块"本来要直接退出"的地方加了一段
**固定、无副作用**的向量忙等：只有 `blkIdx >= batch && n <= 50 && batch >= 3` 的块执行，
它只写自己 `pipe.InitBuffer` 出来的一块 2×512 float 私有 UB，**不碰 GM、不碰 workspace、
不设任何 flag、不跨块通信**。因此输出必然逐位不变（已 27+17 config 实测 0 差异），
能动的只有 tc5/tc11 的**墙钟时间**——那正是信号。

## 一、探针长什么样

插入点：`KernelLinalgEigh::Process()` 里 event 声明之后、`for (b = batchStart; ...)` 之前。

```cpp
constexpr bool    kProbeOn     = true;
constexpr int64_t kProbeLanes  = 512;     // 每块 2×512 float = 4 KB
constexpr int64_t kProbeIters  = 57000;   // ★ 唯一要改的数（第二跑改这里）
constexpr int64_t kProbeBlocks = 0;       // 0=所有空闲块；N=只让前 N 个空闲块跑
if (kProbeOn && n <= 50 && batch >= 3 && blkIdx >= batch &&
    (kProbeBlocks == 0 || blkIdx - batch < kProbeBlocks)) {
    TBuf<TPosition::VECCALC> tPv;
    pipe.InitBuffer(tPv, 2 * kProbeLanes * (int64_t)sizeof(float));
    LocalTensor<float> pv = tPv.Get<float>();
    LocalTensor<float> p0 = pv, p1 = pv[kProbeLanes];
    const float cAdd = 1.0e-7f  + 1.0e-9f * (float)(blkIdx & 7);   // 运行期值，
    const float cMul = 0.9999995f - 1.0e-9f * (float)(blkIdx & 3); // 不可常量折叠
    const float cAxy = -1.0e-7f + 1.0e-9f * (float)(blkIdx & 1);
    Duplicate(p0, 1.0f, kProbeLanes); Duplicate(p1, 0.5f, kProbeLanes);
    for (int64_t it = 0; it < kProbeIters; ++it) {
        Adds(p0, p0, cAdd, 512);   // p0 += cAdd
        Axpy(p0, p1, cAxy, 512);   // p0 += p1*cAxy   ← 依赖链
        Muls(p0, p0, cMul, 512);   // p0 *= cMul
        Muls(p1, p0, 1.0f, 512);   // p1  = p0        ← 跨迭代携带
    }
    SetFlag<HardEvent::V_S>(evt0); WaitFlag<HardEvent::V_S>(evt0);
    const float tail = p0.GetValue(0) + p1.GetValue(kProbeLanes - 1);
    if (tail == 1.0e30f) { PipeBarrier<PIPE_V>(); }   // 永假；只为防 DCE
}
```

- **为什么不会被优化掉**：4 条指令是逐迭代携带的依赖链，初值与 3 个系数都取自 `blkIdx`
  （运行期值，不可折叠）；循环结果进入一个数据相关的分支，分支体是真实副作用（barrier），
  编译器无法证明条件恒假 ⇒ 链不可删。hostsim 实测该段确实执行且**线性**：n=50 b=3 blocks=40
  中位数 0.069 s（w386 同形 0.053 s ⇒ +16 ms）；把次数 ×10 到 570 000 后总时长 0.29–0.62 s
  （`work/w396/timing.log` + 一次 10 倍缩放实验）。
- **值域**：p0 每轮乘 (1−1e−7)(1−5e−7)，57 000 轮后 ≈0.966；`tail` 恒在 ~1e0，
  与 1e30 永不相等 ⇒ 分支永不进入。
- **为什么选 n≤50 且 batch≥3**：n≤50 是**无 workspace** 的纯 UB 路径（写入都是本块的
  `gW/gV`，不经过 workspace），batch≥3 把探针钉在 tc5/tc11（n=50 b=3）这类形状上，
  b=1 的 1 ms 小 case 完全不动。块 `blkIdx>=batch` 今天本来就 `for` 循环零次、直接返回。
- **UB 代价**：只在 n=50 的探针形状上多申请 4 096 B。n=50 现有 147 688 B / 188 416 B，
  加后 151 784 B（80.6 %），**绝对余量 36 632 B**（对比 w385 判死的 2 848 B）。其余形状
  `InitBuffer` 不执行（在守卫内），UB 布局与 w386 完全一致。

## 二、工作量算术（为什么是 57 000 次）

仓库实测向量常数：**16.6 ns / 512-lane 向量指令**（`work/w382 §5`：n=64 的 +104 ms ÷ 6.235 M
次调用；w386/w388 NOTE 沿用）。理论峰值 0.55 ns / 64-lane（64 lane ÷ 1.8 GHz）= 4.4 ns / 512 lane。

每轮 = 4 条 512-float 调用：

| 定价 | 每轮 | 57 000 轮 = W | 占 tc5 76.3 ms |
|---|---:|---:|---:|
| 16.6 ns/调用（实测） | 66.4 ns | **3.785 ms** | **4.96 %** |
| 0.55 ns/lane（理论峰） | 17.6 ns | 1.003 ms | 1.31 % |

空闲块数 = blkNum 40 − batch 3 = **37**：

| 场景 | 并发 | 串行（37 块） |
|---|---:|---:|
| @16.6 ns | +3.8 ms（74→80 ms） | **+140 ms（76→216 ms，×2.83）** |
| @0.55 ns | +1.0 ms（77 ms） | +37 ms（113 ms，×1.48） |
| 若 blkNum 实为 20（AIC 数） | 同左 | 17 块：+64 / +17 ms |

**两个界不可能同时满足**：串行 ≥500 ms 需要 W ≥ 13.5 ms，即并发也要 +13.5 ms = tc5 的 17.7 %；
而 5 % 预算只给到 W ≤ 3.8 ms。二者差 3.6 倍（= 37 块 / 10 倍速率不确定度）。
按题面要求取"仍满足 ≤5 % 的最大工作量"= 57 000 次，串行信号为 **+140 ms（×2.83）**。

## 三、判读表

| tc5 观测（基线 76.3 ms；tc11 基线 71.6 ms） | Δ | 结论 |
|---|---:|---|
| 不变（≤80 ms） | ≤4 ms | **并发**：37 个空闲块与 3 个计算块同波次，W 落在 [1.0, 3.8] ms 合理带内 |
| 113–216 ms | 37–140 ms | **串行**：并发解释需要 W ≥ 37 ms = 每 512-lane 调用 370 ns（实测常数的 22 倍），不可信；隐含并行宽度 = 37W/Δ ≈ 1–4 块 |
| 4 ms < Δ < 37 ms | — | 不确定：需第二跑（见 §四）把 W 单独测出来 |
| tc5/tc11 超时/WA（其余 10 点不变） | — | **串行**且在慢端（37×37 ms = 1.37 s > 单 case 限额） |

**所有 n≥64 的点必须与 w386 逐点一致**（tc1 1.11 / tc2 87.5 / tc3 522 / tc4 0.935 / tc6 358 /
tc7 1.13 / tc8 94.1 / tc9 595 / tc10 0.984 / tc12 344 ms）；任何 n≥64 的点动了就是探针泄漏
——本地已证明不可能（§五）。n≤50 且 batch≥3 的点（至少 tc5/tc11）才允许动；如果 tc1/tc4/tc7/tc10
里也有 b≥3 的，它们同样会动（额外样本，不是缺陷）。

## 四、第二跑（更强、且不依赖任何代价常数）

改**一个数**：`kProbeIters 57000 → 200000` ⇒ 并发 +13.3 ms（17 %），串行 +492 ms（×6.4）。

更推荐的口径（也只有一个数）：`kProbeBlocks 0 → 1`（其余不动）⇒ 只有 1 个空闲块跑，
Δ ≈ W。于是 第一跑Δ/第二跑Δ = **37 ⇒ 串行**，**= 1 ⇒ 并发**，与 W 的绝对值无关。
若把 `kProbeBlocks=1` 同时把 `kProbeIters` 提到 570 000（Δ ≈ 10W = 10–38 ms），
还能顺带证伪"设备编译器把这段删了"（Δ≈0 就说明探针失效，第一跑的"不变"不可信）。

## 五、逐位证据 / 自查（本机）

| 检查 | 结果 | 日志 |
|---|---|---|
| 27-config 动物园（clustered/repeat/hilbert/tiny…）blocks=1 | maxdV=maxdW=0，`#Vdiff=#Wdiff=0` | `work/w396/bc27_blocks1.log` |
| 同 27 config，blocks=40（探针真正执行） | 同上，`WORST maxdV=maxdW=0` | `work/w396/bc27_blocks40.log` |
| 17-config 集（8 题面必需 + 9 扩展），blocks ∈ {1, b, 40} | 17/17 EXACT | `work/w396/bitcmp17.log` |
| strip 后 4 文件包重跑 17-config | 17/17 EXACT | `work/w396/bitcmp17_pkg.log` |
| `presubmit.py w396-block-probe --expect=12 --expect-plat=8` | devcheck/suite/guard 全 PASS，12/12 + 代理 8/12 | `work/w396/presubmit.log` |
| 同上，strip 后的包 | 同样 PASS | `work/w396/presubmit_pkg.log` |

hostsim 只在 `blocks=40` 时进入探针；`blocks=1` 时 `blkIdx=0<3` 不进入（这本身也证明
守卫没有误伤计算块）。

## 六、包与哈希

- 包：`work/w396/w396-block-probe.zip`，**36 215 B**，
  SHA256 `E34A0F2F317FD2AF7925EC56B067FAA7E110215066BAEE6CFD5DFDEE7AFC84C8`。
- kernel（包内 strip 后）：`C17F406252216BF2AE8618CAB083E975910CEF453CCE1201FAD076ABAB682C74`。
- kernel（源目录未 strip）：`0ACE22378FE268B66FF2A8918D038087C05C600978BA5EDD43FBBC1DC5B9BA1E`。

## 七、局限（必须写在结论旁）

- 依赖一条**假设**：探针的固定工作量在每个 AIV 核上不被设备编译器删掉。这一条本地无法证，
  第二跑（`kProbeBlocks=1` + 570 000 次）就是它的证伪实验。
- 若平台按时限把 tc5/tc11 判成 WA/超时，那不是新 bug，而是"串行 + 慢端"这一格；
  其余 10 点必须同时正常。
- 探针不测"块数"，只测"这些块是否重叠执行"；不涉及 workspace、不涉及跨核屏障
  （w387 已证明跨核屏障不可用）。
