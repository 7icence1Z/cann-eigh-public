> **⛔ 历史快照（2026-10-28 追记）**：本文写于 **v1 判题机**时期。
> 判题机已换为 `eigh__v2`：符号须按 **argmax 逐列取正**规范化（[W424](../../docs/W424-新判题机v2与argmax符号口径-20261028.md)）；
> 当前提交包是 `eigh/best-submit-12of12-v2/`（W428，12/12、8/12 点 <100 ms），
> 现状与性能画像见 [W430](../../docs/W430-现状总览-20261028.md)。文中"当前最优 / 当前 best"一律指写成那一刻。

# W386 · 两列打包的 Qv Tier-1 —— 当前 best-submit（平台 12/12，全部 0.00 %）

**一句话**：相对基线 **w372**，只改 n=64 四精度路径 `M1DTridiagQVec64` 用的 Qv 原语：1 列一趟 → **2 列一趟**
（limb stride 64→128 float）、"每依赖层一条 barrier" → **每函数入口一条**；标量 DAG、调用点算术顺序、
4 limb 平面矩阵（16 384 float）全部不动 ⇒ 输出与 w372 逐位不变。w385 是同族的 4 列版（步长 256、
UB 只剩 2 848 B），**未提交**；w386 是它的降风险回退。
真机实测 tc2 **142→87.5 ms**、tc8 **149→94.1 ms**，12 个点里已有 8 点 < 100 ms。

## 一、改了什么（相对 w372；w385 = 未提交的 4 列姊妹版）

| 项 | w372 | w385（4 列，未提交） | **w386** |
|---|---|---|---|
| limb stride | 64 float（1 列一趟） | 256 float（4 组 × 64 列） | **128 float（2 组 × 64 列）** |
| `V,U,B,P,R` | 各 256 float | 各 1024 float | 各 **512** float（`V=16384 … Scratch=18944`） |
| Qv scratch | 94 slot × 64 = 6 016 | 94 slot × 256 = 24 064 | 94 slot × **128 = 12 032** |
| `qbFloats`(n==64) | 23 680 | 45 568 | **30 976** |
| 入口守卫合计 | 98 016 B | 185 568 B | **127 200 B**（余量 61 216 B / 32.5 %） |
| barrier | 每依赖层一条（2 141 945） | 每函数入口一条（4 952） | **每函数入口一条（7 192）** |
| 尾部路径 | `act` 单列 | `act%4` → W=64 | **`act%2` → W=64** |

标量 DAG 一字未改：`generate_qvec.py` 的调度器与算式不变，只把 `STRIDE` 改成 128；
`QvBroadcast4/QvColumnRead4/QvColumnWrite4/QvReplicate4` 换成 `*2`；
两处循环 `jq+=4` → `jq+=2`，loop-1 的 `U += P` 仍按 `j` 升序逐列发出。

## 二、平台实测（12/12，全部 0.00 %）

| tc | 用时 | 说明 |
|---:|---:|---|
| 1 | 1.11 ms | |
| 2 | **87.5 ms** | n=64；w372 为 142 ms（**×0.62**） |
| 3 | 522 ms | |
| 4 | 934.82 µs | |
| 5 | 76.3 ms | |
| 6 | 358 ms | |
| 7 | 1.13 ms | |
| 8 | **94.1 ms** | n=64；w372 为 149 ms（**×0.63**） |
| 9 | 595 ms | |
| 10 | 983.56 µs | |
| 11 | 71.6 ms | |
| 12 | 344 ms | |

⇒ **8/12 已 < 100 ms**（tc1/2/4/5/7/8/10/11）；n=64 两个点的收益全部来自本次 Qv 改写
（142/149 → 87.5/94.1，×0.62/×0.63），其余点相对 w372 基本未变（tc3 523→522，其余 ±1 ms 内）。
w386 就是**当前 best-submit**，已装进 `eigh/best-submit-12of12/`（见同目录 `NOTE-W386.md` 与 `platform-result.json`）。

## 三、逐位证据（hostsim）

- w372 / w385 / w386 三方逐元素位比较，17 个 config 全 **Wdiff=Vdiff=0**
  （8 个题面必需 config + n=64 b=1 u0/u1、b=2 u1、b=4、seed 1/7/999/12345、
  n=128、blocks=40；`work/w386/bitcmp.log`）。
- `work/w383/harness.py --bitcmp` 27-config 矩阵动物园（clustered/repeat/hilbert/tiny…）：
  `maxdV=maxdW=0`，`#Vdiff=#Wdiff=0`（`work/w386/bc27_vs372.log`）。
- strip 后的 4 文件包重跑：17/17 EXACT（`work/w386/bitcmp_pkg.log`）。
- 边界：hostsim 的对齐与事件语义是替身，逐位相同只证明**数值中性**；设备正确性由第二节的 12/12 承担。

## 四、n=64 计数（hostsim 计数桩）

| | w372 | w385 | **w386** |
|---|---:|---:|---:|
| 向量指令 | 6 235 434 | 2 042 202 | **3 346 234** |
| pipe barrier | 2 141 945 | 4 952 | **7 192** |
| lane 运算量 | 399 038 976 | 399 134 208 | **399 070 720** |
| 标量访问 | 1 146 183 | 1 146 183 | **1 146 183** |
| 预测 ms @16.6 ns | 103.5 | 33.9 | **55.6** |

barrier = QvAdd/QvSub/QvMul 调用数（每函数入口 1 条）：3038+1023+3131 = 7 192。
"预测 ms @16.6 ns"是按**向量指令**定价的旧代理，与真机成本模型（36.3 ns / 标量 tensor 访问）不是同一口径，
**不要**拿 55.6 当预期；真机实测是 87.5 ms。

## 五、自查 / 包 / 安装

- `presubmit.py --expect=12 --expect-plat=8`：**12/12 + 平台代理 8/12 PASS**
  （源目录与 strip 后包各一遍）。
- 包：`work/w386/w386-qv-2col.zip`，35 877 B，
  SHA256 `74819B4167791B5C242BF7DBE9968AD071A755276E0D3340F49E5312411065F4`。
- **已装进 `eigh/best-submit-12of12/`**：`op_kernel/linalg_eigh.cpp` SHA256
  `E29CD5987826AA64D729A9C7EA7E0A21DFE8DD3E4ECAD53E3B03D166AFEADBB7`；
  zip 内 strip 后的那份是另一个哈希
  `6C5B63A2B25203ABBFA567EDD1E5116B48E4ADF389C86A428F591D14DB0F6EDD`，两者不要混用。
- UB 余量 61 216 B（32.5 %），比 w372 的 90 400 B 紧，但远宽于 w385 的 2 848 B（1.5 %）——
  同族"贴边预算"的历史全是 RE。

## 六、后继

- 后继候选（**2026-10-28 更新**）：`w387-par-canary` **真机已判死**——多块形状全部 WA 100 % ⇒
  跨核屏障不可用、多核关闭，n=200/256 到不了 100 ms；`w388-stack`（laed4 逐元素批处理 + 独立 TBuf）
  **已投平台、等结果**；`w389-stack-safe`（带余量回退的 w388）待平台；`w392-secular-vec`
  （w388 之上的世俗求和向量化）本地逐位等价、待平台。均不替换 W386
  （见 `eigh/CHANGELOG.md` §W387/W392）。

---

## w404: scalar-to-vector staging (A1), on top of w386-qv-2col

`constexpr bool kDeltaPlanar` (default **true**) re-expresses the laed4 secular delta array
`DELTAB` as a planar hi/lo pair instead of interleaved TwoFloat, and implements the four
`DELTAB[j] -= eta` loops as 22 64-lane vector instructions per 64 elements
(`DltSubBlk` / `DltSubEta`). Set it to `false` to restore the w386 layout *and* the scalar
loop in one line.

Why: `DELTAB -= eta` is 3 033 264 of the kernel's 18 006 221 scalar tensor accesses at
n=256, and it is the only bucket above 1 M that is a pure contiguous elementwise map (the
laed4 psi/phi reductions cannot be vectorised without reordering the sum, the
`DELTAB = DB - c` loops need a scalar `DB` read per element, and dlaed3's 2.1 M GM reads
would need DMA). Prediction: -110.1 ms of scalar work, +4.6 ms of vector work, net
**-105.5 ms** at n=256.

Correctness: 27/27 zoo configs are bit-identical to w386 (`max|dV| = max|dW| = 0`), as are
the 17-config set and `blocks=40`. A control build (planar layout, scalar loop) reproduces
the w386 access counters exactly, so the refactor is count-neutral.

Memory: no new DMA, no new GM buffer, GM slice unchanged (`EighGmTfSlots` untouched — for
n > 50 laed4 runs on the `gtile`-backed `secular` context, so the planar planes live in
gtile). All-UB path (n <= 50): `DLM +236` slots, `m1Floats +608` floats (+2432 B).

Full write-up: `work/w404/REPORT.md`.
