# W388 · 两胜合一（w386 的 Qv 两列打包 + w383 的 laed4 逐元素批处理），镜像用专用 UB 瓦片

**一句话**：基座是 `w386-qv-2col`，把 w383 里**逐位中性**的那一半搬过来——4 个 Newton
更新循环 `DELTAB[j] -= eta` 与 5 个 init 循环 `DELTAB[j] = (D[j]-d1)-d2` 走平面 hi/lo
镜像；求和循环（`psi/dpsi/phi/erretm`）**保持标量**（这才是 w383 逐位相同的根因）。
不同点是**不再从 `gtile` 里切偏移**，而是 `pipe.InitBuffer(tSec, …)` 申请独立瓦片。

## 一、相对 w386 的改动

| 项 | 内容 |
|---|---|
| 新瓦片 | `TBuf tSec` + `pipe.InitBuffer(tSec, secFloats*4)`；`gsec = secFits ? &tSecV : nullptr` |
| 瓦片大小 | `4*((n+9)/8*8) + 14*64` float（n>50）；n=64/128/200/256 ⇒ 1 184/1 440/1 728/1 952 float |
| 平面步长 | `((k+9)/8)*8`（8 float = 32 B 对齐），比 w383 的 `k+2` 多了对齐补齐 |
| 布局 | `hi[0,SP) lo[SP,2SP) pole.hi[2SP,3SP) pole.lo[3SP,4SP) scratch[4SP,4SP+896)` |
| 穿参 | `gsec` 加到 `M1DSolve2Gm/M1DScaleAndDlaed0/M1DDlaed0/M1DDlaed1/M1DDlaed3`（各 1 个尾参） |
| 入口守卫 | `… + secFloats` 计入；合计 n=64 **131 936 B / 188 416**（余量 56 480 B） |
| 运行期检查 | `4*sp + 14*kDvChunk <= gsec->GetSize()` 不满足 ⇒ `dv.ub=nullptr` ⇒ 完整标量回退 |
| 其余 | laed4 区域与 w383 **逐字节相同**（26 821 chars），仅镜像构造/分配不同 |

镜像 float 数：`4*SP + 896`。`k ≤ n` 恒成立（`M1DDlaed2` 的合并计数 ≤ n），
实测 kMax = 64/128/193/244（n=64/128/200/256），故按 n 分配足够。

## 二、逐位证据

- `harness.py --bitcmp` 27 config：对 w386 **27/27**、对 w372 **27/27**，`maxdV=maxdW=0`，
  `#Vdiff=#Wdiff=0`。
- 17 config（8 必需 + n=64 b=1 u0/u1、b=2 u1、b=4、seed 1/7/999/12345、n=128、blocks=40）：
  **17/17 EXACT**；strip 后的 4 文件包重跑同样 17/17。
- `gtile->SetValue` 出现 0 次（w383 是 2 次）⇒ 镜像确实搬出了 gtile。

## 三、计数（n=64/128/200/256，laed4/secular 标量）

w372 = w386：513 312 / 2 260 200 / 5 175 816 / 8 330 228
**w388：275 104 / 1 189 736 / 2 704 564 / 4 361 924**（−46.4…−47.7 %，预测 −8.1/−36.4/−84.0/−134.9 ms）
全核标量：908 487 / 2 934 749 / 7 355 427 / 10 630 599（w386：1 146 183 / 4 003 677 / 9 824 307 / 14 594 855）
n=64 向量指令 3 346 234 → 3 385 812；lane 元素 399 070 720 → 400 651 200。

## 四、自查 / 包

- `presubmit.py --expect=12 --expect-plat=8`：**12/12 + 代理 8/12 PASS**，strip 后包重跑同样。
- 包：`work/w388/w388-stack.zip`，36 888 B，
  SHA256 `DA7692F83C0B8B9AFFF82CEADB70E8F43969C51169E1360B64E7D48A15E1E364`；
  kernel SHA256 `6C696EE8FA992061C327B7C58156E8AAA270D2647AA718E19F1612BAAD75D44D`。

## 五、待真机

**状态（2026-10-28）：已由用户投平台，结果未回。**

1. **w383 的 n=64 真机 Runtime Error 真因未知**。语义重叠这一类在 w388 里由构造消除
   （独立 `InitBuffer`，不依赖手算偏移；平面 32 B 对齐；入口守卫含新瓦片），但若崩溃另有
   原因（`EVENT_ID7` 复用、非 8 倍数 count 的向量尾块、`GetSize()` 语义），w388 可能复现。
   ⇒ 先冒烟 tc2/n=64，预期与 w386 **逐位相同**。
2. `Add/Sub/Duplicate` 在 hostsim 是 f32 逐元素替身；真机若中间寄存器精度不同，
   逐位性会破（算法仍与 w383 相同，误差量级不变）。
3. n=256 余量 37 536 B，比 w386（45 344 B）紧。
