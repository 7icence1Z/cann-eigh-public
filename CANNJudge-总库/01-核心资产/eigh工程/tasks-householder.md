# 任务书 · Householder 改造 · eigh 特征向量符号对齐（唯一能 Pass 的路径）

> 依据：`02-资料/侦察与情报/判分逆向-20261011/判分机制逆向报告-20261011.md` §8（仿真）、§11（符号实验）
> 前置结论（已实测、不可再议）：
> 1. `precision_ratio` = **逐元素 isclose 匹配率**，Pass 门槛 `error_ratio ≤ 1e-4`（≥99.99% 元素一致）；
> 2. 我们的 **λ 完全正确**（本地误差 1e-6 级）；**Q 除"每列全局符号"外与 golden 完全一致**（`|Q|` 匹配 1.0000、列序 identity）；
> 3. **Q 逐元素匹配恰 0.5000**（列符号一半相反）⇒ 这就是 pr≈0.5 的来源；
> 4. **三条事后符号规范化规则（最大绝对值/第一个非零/对角为正）实测全部劣于原样**（pr 均值 0.589 / 0.499 / 0.515 / 0.552）；
> 5. 7 支独立实现都能 pr=1 ⇒ **golden 的符号来自某个具体算法的自然输出**，且这些队伍与 golden 同算法族。
>
> **⇒ 本任务的目的：把 kernel 从 two-sided Jacobi 换成与 golden 同族的算法路径，让特征向量符号由算法自然产生。**

---

## 0. 先读

1. `TASK-BRIEF.md`（共享上下文：接口契约 / 环境 / 纪律）
2. `docs/接口契约-官方eigh骨架.md`（提交面 4 文件、tiling ABI）
3. `docs/验证-CPU域端到端.md`（本机 CPU 域仿真链路，**必须 cores=1**）
4. 判分逆向报告 §8/§11（为什么必须改算法）

---

## 1. 目标与验收

**目标**：实现 `Householder 三对角化（dsytrd 路径）+ 隐式 QL/QR（dsteqr 路径）`，使输出特征向量的**列符号**与 golden 逐列一致。

**验收（两级）**

| 级别 | 判据 | 通过线 |
|---|---|---|
| L1 本地数值 | λ `atol/rtol ≤ 1e-4`；`‖QᵀQ−I‖_F ≤ 1e-4`；`‖A_eff − Q diag(λ) Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F` | 全 PASS（现有 v8 已达标） |
| **L2 符号对齐（新增、关键）** | 与 `np.linalg.eigh` 的逐列符号一致率：`∀j: dot(q_j^gold, q_j^ours) > 0` | **100%（或一次性全列翻转后 100%）** |
| L3 平台 | 提交后 `precision_ratio = 1`（12/12 Pass） | Pass |

**L2 是本次任务的成败线**：L1 已达标却仍然 0 分，卡的就是 L2。

---

## 2. ★ G0 可行性闸门（纯 Python，1 小时内完成，先做再动手）

> **目的：避免为一个可能无解的方向投入数周。** G0 不通过就不要写 Ascend C。

### G0 要回答的问题
**LAPACK 家族内部，特征向量符号是否一致？** 具体：
- `np.linalg.eigh`（= LAPACK `dsyevd`，divide & conquer）
- `scipy.linalg.eigh(driver='ev')`（= `dsyev`，Householder + 隐式 QL/QR）
- `scipy.linalg.eigh(driver='evr')`（= `dsyevr`，MRRR）
- `scipy.linalg.eigh(driver='evd')`（同 numpy）

若 `ev` 与 `evd` 的符号**一致** ⇒ 复刻 `dsyev` 路径即可对齐 golden（**G0 通过，继续 T1**）。
若**不一致** ⇒ golden 用的是哪一支变得关键，需按 §2.3 处置。

### 2.1 实验脚本（`ref/g0_symbol_probe.py`，写区见 §5）
```python
import numpy as np, scipy.linalg as sla
rng = np.random.default_rng(20261011)
def sym(n):
    X = rng.standard_normal((n, n))
    A = (X + X.T) / 2
    return A.astype(np.float64), A.astype(np.float32)

for n in (8, 16, 64, 128):
    Ag, Af = sym(n)
    w_np, Q_np = np.linalg.eigh(Ag)                    # dsyevd
    out = {}
    for drv in ('ev', 'evr', 'evd'):
        w, Q = sla.eigh(Ag, driver=drv)
        # 列对齐（λ 升序，直接用列内积判符号）
        dots = np.array([np.dot(Q_np[:, j], Q[:, j]) for j in range(n)])
        out[drv] = dict(
            lam_max_err=float(np.abs(w - w_np).max()),
            absQ_match=float(np.isclose(np.abs(Q), np.abs(Q_np), rtol=1e-6, atol=1e-8).mean()),
            sign_neg=int((dots < 0).sum()),            # 应为 0
            sign_pos=int((dots > 0).sum()),
        )
    print(f'n={n}')
    for k, v in out.items():
        print(f'   vs numpy  driver={k:4s} {v}')
```
**判读**：
- `absQ_match = 1.0` 且 `sign_neg = 0` ⇒ 该 driver 与 numpy **符号一致** ✓
- `absQ_match = 1.0` 但 `sign_neg ≈ n/2` ⇒ 符号**不一致**，需要复刻该 driver 的完整流程才能对齐

### 2.2 G0 通过线
- 任一 driver 满足 `sign_neg = 0` ⇒ **通过**，记录该 driver 作为实现参照（写进 `ref/README.md`）。
- 全 driver 都 `sign_neg > 0` ⇒ 转 §2.3。

### 2.5 ★ G0 实测结果（2026-10-11 已跑，`ref/README.md` 有完整表）

| n | `driver='ev'` vs numpy | `driver='evd'` vs numpy |
|---|---|---|
| 4 / 8 / 16 / 24 | **0** ✓ | **0** ✓ |
| **32** | **13/32 ✗** | 0 ✓ |
| **64** | **30/64 ✗** | 0 ✓ |
| **128** | **59/128 ✗** | **1/128 ✗** |

**结论与修订**：
1. **「复刻 dsyev 就能对齐 numpy」被证伪**（n ≥ 32 差一半列）；`|Q|` 恒 1.0000，只有符号分歧。
2. **n ≤ 24 是"符号安全区"**：`dsyev` ≡ `dsyevd` ≡ `dsteqr`（dsyevd 在 n<25 内部退化为 dsteqr）⇒
   **这一尺寸下"实现 LAPACK 路径"与"golden 是 numpy"两种假设给出同一目标**，可作干净判据。
3. **n=128 连 dsyevd 自己都漂 1 列**（numpy vs scipy）⇒ 符号还敏感于 BLAS/内存布局/分块。
4. **⇒ 本任务书新增里程碑 M1（见 §3.0），并把"先做小 n 验证"置于所有大规模工作之前。**

### 2.3 G0 不通过时的处置（不要自行扩大范围，报主 Agent）
1. **追加实验**：`dsyevd` 的内部路径 —— 对 n ≥ 25（dsyevd 的 D&C 阈值）符号是否由分治合并决定；对 n < 25 是否退化为 `dsteqr`（若是，可先用小 n 对齐）。
2. **改判 golden 来源**：平台 golden 也可能是**平台自己的 Ascend 参考实现**（不一定是 numpy）。此时 G0 无法判定，转 §2.4。
3. **止损选项**：若判定"符号不可复刻"，则 eigh 在原理上无法 Pass，应把资源转向其他题（det / pinv / solve 等，榜上有 Pass 队伍）。

### 2.4 备用取证（仅在 2.3-2 触发时用，消耗提交额度，需逐次批准）
- 提交"Q = 本地 `scipy.eigh(driver='ev')` 结果（对**平台数据**）"——但平台数据 unknown seed，**不可行**；
- 唯一可行：把"我们复刻的 LAPACK 流程"直接提交，用平台 pr 反证 goldening 家族（等价于 T3 的验证，不额外开实验）。

---

## 3. 分阶段任务（G0 通过后执行）

### T0 · ★ 里程碑 M1：n ≤ 24 小尺寸路径先行（**必须最先做，1 次提交定方向**）

**动机**：G0 证明 **n ≤ 24 时 `dsyev` ≡ `dsyevd` ≡ `dsteqr` 符号完全一致** ⇒ 该尺寸下"实现 LAPACK 路径"
与"golden 是 numpy"两种假设指向**同一个目标**，判据干净、不被 D&C 分歧污染。

**做法**（单变量、可回退）：
- 在 kernel 内**按 n 分流**：`n ≤ 24` 走**新写的 Householder + 隐式 QL/QR**；`n > 24` **保留现有 Jacobi(v8)**
  ⇒ 其他 10 个 case 维持原状、不会崩、pr 不劣化；只有 tc0/tc6（n=16）被换路径。
- 只要求新路径在 n ≤ 24 上 L1（三判据）+ L2（符号与 numpy 一致）双达标。

**M1 判据（一次提交即可判定）**：
| 观测 | 结论 |
|---|---|
| tc0/tc6 的 pr 从 **0.6250 / 0.6875 → 1.0000** | ✅ **方向确认**：golden 走 LAPACK/dsteqr 路径 ⇒ 全速推进 T1/T2/T3 到大规模 |
| tc0/tc6 仍 ≈0.5~0.7（未提升） | ❌ golden **不是** LAPACK 路径（是别的实现/或依赖 BLAS 细节）⇒ 转 §7 止损评估 |

**成本**：1 次提交额度。**信息量**：决定后续数周是否值得投入。
**注意**：tc3/tc9 的 n=15 也在安全区（n<25），可一并作为第二判据（其 pr 目前 0，若变 1 则更强）。

### T1 · Householder 三对角化（`dsytrd` / `dsytd2` 路径）
- **数学**：`A = Q1 T Q1ᵀ`，T 三对角。
- **★ 符号关键点：`dlarfg` 的 Householder 向量符号约定**
  ```
  beta = -sign(alpha) * ||x||₂            # LAPACK dlarfg 的写法（sign(0)=+1）
  v    = x - beta * e1 ;  v1 := 1         # 归一化第一个分量
  tau  = (beta - alpha) / beta
  ```
  **必须精确复刻 `-sign(alpha)*norm` 这一条**；任何"取正号"的写法都会让后续符号随机化。
- 实现顺序：**先 unblocked（`dsytd2` 直译）保证正确性 + 符号**，再考虑 blocked（nb=32, `dsytd2 + dsyr2k`，Cube 参与）做性能。
- 写区：`work/householder/tridiag/`

### T2 · 隐式 QL/QR（`dsteqr` 路径）
- **★ 符号关键点：`dlartg`（Givens 旋转生成）的分支规则**
  ```
  if |f| > |g|: t = g/f ; c = 1/sqrt(1+t²) ; s = t*c
  else:         t = f/g ; s = 1/sqrt(1+t²) ; c = t*s
  r = sign(c)*f + sign(s)*g              # 注意符号项
  ```
  以及 QL/QR 迭代中 **shift 的选择（Wilkinson shift）与收敛判据**。
- 每个 Givens 旋转都要按 LAPACK 的顺序**累积到 Z**（`dsteqr` 里 `Z` 的更新顺序决定了最终符号）。
- 写区：`work/householder/steqr/`

### T3 · 累积、排序与 L2 闸门
- `Q = Q1 · Z`（两次累积的顺序必须与 LAPACK 一致：先三对角化的 `dorgtr`/`dormtr`，再 `dsteqr` 的 Z）。
- **特征值升序 ⇒ 对 (λ, Q) 做同一置换**（现有 `SortAscendingWithQ` 可复用）。
- **L2 闸门脚本 `ref/check_symbol.py`**：
  - 用 `ref/cases/manifest.json` 的用例；对每个用例同时跑 ① 我们的实现 ② `np.linalg.eigh`
  - 输出：`n / batch / uplo / λ 最大误差 / 正交性 / 重构 / 列符号一致率 / 是否存在一次性全列翻转`
  - **通过线：全部用例 `sign_neg = 0`**（或 `sign_neg = n`，即"整体差一个全局符号"——那说明累积顺序差一步，需查 T3 的乘积顺序）。
- 写区：`ref/**`（仅 `check_symbol.py`）、`work/householder/verify/`

---

## 4. 纪律与坑

**纪律**
1. **先正确性（L1+L2）后性能**：L2 没过不许做优化。
2. **每版备份 + CHANGELOG**：快照进 `versions/`，条目写进总库 `CHANGELOG.md`（含提交 id / pr 逐位 / 时间 / 结论）。
3. **单变量**：一次只改一处，改前先复现基线。
4. **数据三对齐**：口径 / 单位（平台 `time` 是 **μs**，ranking 里的 `time` 是 **ms**）/ 同一提交来源。
5. **敏感零明文**：不把平台凭据 / 会话写进任何报告。
6. **提交纪律**：只用 U-Illll 账号；日限 50；**提交前必过 L2 闸门**；提交后立即用 `poll_sub.js` 取回执。

**已知的坑**
- **CPU 域仿真必须 `cores=1`**：`tikicpulib` 多进程都报 `blockIdx=0` 且共享 GM，多核结果不可信。
- **proto 仿真的 kernel ≠ 提交版 kernel**：跑之前确认 `proto/op_kernel/linalg_eigh.cpp` 与要验证的版本 md5 一致（可用 `proto/sim/` 现成链路，已适配提交版 tiling）。
- **proto 检验代码曾有 transposition bug**（重构项用列主序索引）——已修，若回退过版本需重新确认。
- **UPLO 未选中三角含垃圾值（1e30）**：三对角化只能读选中三角，读到垃圾会让 λ 直接崩。
- **`-sign(alpha)*norm` 与 `sign(0)` 约定**：LAPACK 的 `dlarfg` 对 `alpha==0` 有专门分支，别漏。
- 若在 Ascend C 里用 `sqrt`，注意设备端 `__builtin_cce_sqrtf` 精度（v8 里已用牛顿步精化）。

---

## 5. 写区划分（并行执行体契约）

| 写区 | 内容 | 归属 |
|---|---|---|
| `ref/g0_symbol_probe.py`、`ref/check_symbol.py`、`ref/README.md` | G0 实验与 L2 闸门脚本 + 实测结果 | 任一执行体（先到先得，勿并写） |
| `work/householder/tridiag/**` | T1 三对角化（含符号复刻） | 执行体 A |
| `work/householder/steqr/**` | T2 隐式 QL/QR | 执行体 B |
| `work/householder/verify/**` | T3 累积/排序/对照 | 执行体 C |
| `proto/op_kernel/linalg_eigh.cpp` 等提交面 4 文件 | **仅主 Agent 写**（避免并发破坏提交面） | Reasonix（主） |

---

## 6. 交付物

1. `ref/g0_symbol_probe.py` + **实测输出**（写进 `ref/README.md`，不许编造）
2. `ref/check_symbol.py` + 逐用例符号一致率表
3. T1/T2/T3 的 Ascend C 实现（CPU 域可跑通，三判据 PASS）
4. 平台提交回执（目标 `precision_ratio = 1`）
5. `work/householder/*/README.md`，末尾写 `## 交接说明`（算法要点 / 卡点 / 下一步）

---

## 7. 止损线

- **G0 不通过且 §2.3-2 无法判定** ⇒ 停止 eigh 的算法改造，把资源转向有 Pass 队伍的题。
- **G0 通过但 T1/T2 在 2026-10-25 前仍无法做到 L2 = 100%** ⇒ 停止，保留 v8 作为"数值正确但 WA"的存档，避免体力无底洞。
