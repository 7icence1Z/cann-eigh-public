# W571y 阶段A「同步删除」安全性审计（只读静态判决）

`var_pA_safe` 能否作为下一次提交 = **可**; 最危险的删除点 = **基线 `:4022-4023`（唯一一处，判 🟢）—— 但整份方案真正的危险项不是这次删除，而是 `tLane` 5632 B 撑出来的 UB 预算悬崖（`:6171` 守卫 ⇒ 静默 `return` ⇒ 该格 `WA` ⇒ `latest` 模式下清零）**; 后扫等价位置映射是否成立 = **部分**（性质级成立、站点级不成立）; 判决 = **删同步不构成 WA 风险，可以提交；真正需要在上板前过一遍的是 UB 预算与 `Gather` 广播两条，二者都不是同步问题**

> **审计口径**：本机**无 NPU、无 `ccec`/`bisheng`**（已验证：`C:\Program Files\Huawei` 为空，`Get-Command ccec,bisheng` 无结果），**也不允许碰板、不允许改 `work\`**。因此除明确标注的数字外，本文所有结论都是 `[静态分析]` / `[推导]`。全篇不出现任何毫秒/微秒/纳秒量。

---

## 0. 七行摘要

1. **`var_pA_safe` 可提交；同步删除本身判 🟢**。理由不是「hostsim 绿了」，而是两条独立的**机制**论证：(a) 删掉的那一对 `SetFlag/WaitFlag<HardEvent::V_S>` 唯一服务的消费者是 `:4024` 的 `Sm.GetValue(R0)`，经本次改写该消费者**整条消失**，而该迭代体内**再没有任何 `PIPE_S` 指令碰过 `R0`** ⇒ 跨流水依赖不存在 ⇒ 无需任何同步；(b) 本工程的构建范式（`npu_op_kernel_*` 自定义算子工程）**默认带 `--cce-auto-sync=on`**（`[官方]`，见 §2.1），毕昇编译器会对 `LocalTensor::GetValue`/`SetValue` 与 `PIPE_V` 之间的双向依赖**自动插入** `V_S`/`S_V` ⇒ 即使我 (a) 判错了，编译器也会把它补回来，**不可能**出现「必需的 `V_S` 被删掉」。
2. **前提修正（必须先说）**：任务书说的「`13` 处 `V_S` 删除」在源码上**不成立**。`mk_phaseA.py` 的 `13` 是 **13 个改动点**，其中 `A-9..A-13` 是**同一个替换**（基线 `:4022-4029` 整段 → variant `:4045-4055` 的矢量链）。**真正被删掉的 `V_S` 只有一对：基线 `:4022-4023`**，它位于 `for (int64_t k = 0; k + 2 < n; ++k)` 体内（基线 `:3902`），因此**每算一个矩阵执行 `n−2` 次**。Δ 算式自洽：`Δpairs = −(n−2)`、`ΔV_S 计数 = −2(n−2)`、`ΔS_V = 0`，与 `15: 45→32 / 16: 48→34 / 50: 155→107 / 64: 197→135` 四个数字**逐格吻合**。
3. **`cf` 站点判 🟢（矢量域闭环）**。基线的 `cf` 只活两处：`:4027 cfS=-cf`（GPR 算术）与 `:4029 AscendC::Axpy(Sm[T3], Sm[tA+k*pad], cfS, np)`（`cfS` 是**立即数**，不进 UB）。改写后 `cf` 走 `Lane[sScr]→Lane[sCfS]→Gather→Mul/MulAddDst`，**生产者与消费者全部在 `PIPE_V`**，同流水顺序保证成立 ⇒ 不需要 `V_S`。它**从不进入标量域**（无线程内分支、无数组下标、无 `SetValue` 地址依赖）。
4. **`xn==0` 回退判 🟢（因为阶段A根本没碰它）**。`eS/tS/dS` 在 `var_pA_safe` 里**仍是 GPR 栈数组**，`:3933` 的 `continue` 原样保留，`M1DALineSweepScalarLegacy` **不存在**，`sXnS/sDS/sES/sTS` 四个槽**各只出现 1 次（只有声明、零使用）** ⇒ 阶段A对这个分支的影响是**零**。命中概率：4 个评测形状是稠密输入 ⇒ `[推导]` ≈ 0，`[实测]` 8 个小格上 `:3923` 执行次数 = `:3905` 执行次数 = `14/13/144/248`（0 次命中）；**但对角/三对角/带状输入会是 100% 命中**，该分支是活路径。
5. **跨迭代屏障判 🟢**。`k→k+1` 的 RAW 全部由**下一轮**的 `:3907-3908`（`V_S`，排空整条矢量流水 ⇒ 覆盖上一轮 `:4031/:4033` 的 `M1DRowUpd` 与上一轮的 `ReduceSum`）兜住；`R0` 的 WAR（`:3911` 标量读 vs `:4021` 矢量写）由 `:3925-3926` 的 `S_V` 兜住（标量在 `:3913` 已消费 `xn`，故 `:3926` 到达时 `:3911` 的 load 必已落定）。**`ReduceSum` 本身不隐含任何 `V_S`**（它是一条 `PIPE_V` 指令）；「`ReduceSum` → `GetValue`」这条依赖的同步在 `cce-auto-sync=on` 下是**编译器强制插入的**。
6. **后扫等价映射 = 部分**。后扫 `:4147-4245` 全循环体 **0 对** 同步（`[静态分析]`，grep 无 `SetFlag`/`WaitFlag`），但它的成因不是「扫程不需要同步」，而是「**它的唯一标量 UB 读（`:4154`/`:4191` 的 `Sm.GetValue(tA+k*pad+k+1)`）读的是标量写过的位置**（正扫 `:3924` 的 `SetValue`）⇒ 同流水、无跨流水依赖」。正扫第 3 站点护的 `:4024` 读的是**矢量写过的位置**（`:4021` 的 `ReduceSum`）。**两者是镜像，不是同型** ⇒ 站点级一一对应不成立；成立的只是「删掉该站点之后，正扫剩下的标量读与后扫同型或被 SYNC-1/SYNC-2 窗口覆盖」这一**性质级**映射。
7. **顺带查出的两件事（都不由阶段A引起，但都要写进交接）**：(i) 基线 `:4036-4038` 三句 `Sm.GetValue` 直接跟在矢量 `M1DRowUpd`（`:4033`）后面、**手写同步为零**，在 `cce-auto-sync=on` 下由编译器补 —— 这解释了基线为什么能 `12/12 Pass`，也说明**「基线能跑」不能当成「手写同步图完备」的证据**；(ii) `tLane` 5632 B 是本次唯一会让整格**静默归零**的风险（`:6171` 守卫 `return`），而且它只用到了 `laneFloats` 的前 1024 个 float（`sOne=960..1023` 是最高被用到的槽）⇒ **把 `laneFloats` 从 1408 降到 1024 可以白拿 1536 B 余量**。

---

## 1. 正扫 ↔ 后扫 同步位置全映射表（本报告最重要的一张表）

### 1.1 正扫：3 对同步、逐对点名生产者和消费者

正扫循环体 = 基线 `:3902`（`for (int64_t k = 0; k + 2 < n; ++k)`）到 `:4035`（`}`）。体内 `SetFlag`/`WaitFlag` **恰好 3 对**（`[静态分析]`，逐行读全 + grep）：

| 站点 | 基线行号 | 类型 | 生产者（写方） | 消费者（读方） | 依赖类别 | 阶段A 是否删 |
|---|---|---|---|---|---|---|
| **SYNC-1** | `:3907-3908` | `V_S` | `:3906 ReduceSum(Sm[R0],…)` **及** 上一轮 `:4031/:4033 M1DRowUpd` 的全部矢量写 | `:3909 GetValue(tA+k*pad+k)`、`:3910 GetValue(tA+k*pad+k+1)`、`:3911 GetValue(R0)` | **V→S RAW** | ❌ 保留 |
| **SYNC-2** | `:3925-3926` | `S_V` | `:3924 Sm.SetValue(tA+k*pad+k+1, lead)` | `:4031 M1DRowUpd` 内 `:3257 Gather(Sm[tCoefD], Sm[tA+k*pad+k+1], …)`（`coefBase=tA+k*pad+k+1`, `coefStride=1` ⇒ `j=0` 取到的正是 `lead`）；`:4033 M1DRowUpd` 内 `MulAddDst(…, Sm[tA+k*pad], …)`（`src0RepStride=0` ⇒ 读**整行** `row_k`，含下标 `k+1`） | **S→V RAW**（兼：`R0` 的 WAR，见 §4.2） | ❌ 保留 |
| **SYNC-3** | `:4022-4023` | `V_S` | `:4021 ReduceSum(Sm[R0], Sm[T3], Sm[P1], np)` | **`:4024 const float cf = -0.5f * tauU * tauU * Sm.GetValue(R0);`** | **V→S RAW** | ✅ **删（唯一一处）** |

**SYNC-3 的消费者只有一个，且只有这一行。** 证据：在 `M1DALineSolve` 体内，`Sm[R0]` 被**标量读**的位置只有 `:3911` 与 `:4024` 两处（`[静态分析]`，`:4250 const int64_t SG = R0;` 只是**缓冲区别名**，不产生 UB 读）。`:3911` 由 SYNC-1 覆盖；`:4024` 由 SYNC-3 覆盖。`:4024` 一消失，SYNC-3 就**没有任何剩余消费者**。

### 1.2 后扫：0 对同步、逐点核对其标量读的性质

后扫 = 基线 `:4147`（`for (int64_t k = n - 3; k >= 0; --k)`）到 `:4245`（`}`）。**循环体内 `SetFlag`/`WaitFlag` 数 = 0**（`[静态分析]`；`M1DALineSolve` 全函数的手写同步行只有 `3907 / 3925 / 4022 / 4135 / 4137 / 4251`，其中 `4135-4138` 在循环**外**、`4251` 在两扫都结束之后）。体内唯一进标量域的地方：

| 后扫体内标量 UB 访问 | 行号 | 读/写 | 那一格**上一次**是谁写的 | 是否需要跨流水同步 |
|---|---|---|---|---|
| `const float tk = tS[k];` | `:4148` | 读 `tS` | **GPR 栈数组**（正扫 `:3921`） | **不是 UB 访问**，无需同步 |
| `Sm.GetValue(tA + k*pad + k + 1)`（n≤16 分支） | `:4154` | 读 UB（一个字） | **标量写**：正扫 `:3924 SetValue` | **不需要**（同流水程序序） |
| `Sm.GetValue(tA + k*pad + k + 1)`（n>16 分支） | `:4191` | 读 UB（一个字） | **标量写**：正扫 `:3924 SetValue` | **不需要** |

其余全是 `PIPE_V`：`:4152 Duplicate(PAY)`、`:4162 Gather`、`:4172/:4177 MulAddDst`、`:4187/:4189 Duplicate(PAY)`、`:4237 Add`（`yw` 折半树）、`:4242 Muls(T3, row_k, -tk)`、`:4243 M1DRowUpd`。

### 1.3 映射结论：站点级**不成立**，性质级**成立**

| 正扫站点 | 后扫「等价位置」 | 映射是否成立 | 判据 |
|---|---|---|---|
| SYNC-1（V→S RAW，读矢量写的数据） | 无对应站点 | **形式不成立** | 后扫不读矢量写的数据 ⇒ 没有这条依赖，也就没有「对应站点」可指 |
| SYNC-2（S→V RAW，读标量写的数据） | 无对应站点 | **形式不成立** | 同上：后扫没有「标量写后立刻被矢量读」的模式 |
| SYNC-3（V→S RAW，只护 `:4024`） | **相当于后扫的「第 2 处标量读」`:`4154/`:4191`** | **性质成立、站点不成立** | 正确的对应关系是「**一个只剩纯矢量段的扫程体，体内 0 对同步**」。阶段A 之后正扫 `:3951`（变体 `:3973`）之后的整段就是纯矢量段 ⇒ 与后扫**同型**；而 `:4045-4055` 那条 `cf` 矢量链（变体）与后扫 `:4242-4243` 那一小段是**完全同一形态**：`Muls` 出系数 → `M1DRowUpd` 消费，**中间零同步** |

**⇒ 「后扫没有同步所以正扫也可以删」这句话本身是错的推理；正确的推理是「正扫删完之后，剩下的部分与后扫是同一种东西（纯 `PIPE_V` 段）」**。任务书要求判断「后扫等价位置映射是否成立」，答案是 **部分**：不能拿后扫当「逐点对标表」用，只能当「同型范式」用。

---

## 2. `cf` 站点数据竞争逐点判决

### 2.1 前置事实（这一步必须先钉死，它决定了整份审计的底色）

`[官方]`（本次直连复核，`https://raw.gitcode.com/cann/asc-devkit/raw/master/docs/zh/api/SIMD-API/basic_api/sync_control/intra_core_sync/key_features.md`，2026-11-04 抓取，master 提交 `d231812bdb4e`）：

- 「**异构编译直调（`<<<>>>`调用）、核函数（Kernel）直调算子工程以及自定义算子开发工程已默认设置 `--cce-auto-sync=on`**，如果开发者手动设置 `--cce-auto-sync=off`，毕昇编译器无法自动插入同步。」
- 「多流水同步：Vector 计算单元中，毕昇编译器支持自动插入 **`PIPE_V` 与 `PIPE_S`**、`PIPE_MTE2` 与 `PIPE_S`、`PIPE_MTE3` 与 `PIPE_S` 之间的多流水同步（**双向**）。」
- 「属于 `PIPE_S` 的接口必须在以下接口集合内：Tensor 标量读写：**`LocalTensor::GetValue`、`LocalTensor::SetValue`**、`LocalTensor::operator()`、…」
- 官方**自动同步日志样例**（原文）：输入是
  ```cpp
  Vector_OP1(dstLocal, params);
  ave_tmp = dstLocal.GetValue(0);
  Vector_OP2(dstLocal, params);
  for (int i = 0; i < ave_tmp; ++i) { dstLocal.SetValue(i,0); }
  ```
  编译器插入后变成
  ```cpp
  Vector_OP1(dstLocal, params);
  AscendC::SetFlag(EVENT_ID0); AscendC::WaitFlag(EVENT_ID0);   // ← 就是我们的 SYNC-1
  ave_tmp = dstLocal.GetValue(0);
  AscendC::PipeBarrier();
  AscendC::SetFlag(EVENT_ID0); AscendC::WaitFlag(EVENT_ID0);
  Vector_OP2(dstLocal, params);
  AscendC::SetFlag(EVENT_ID0); AscendC::WaitFlag(EVENT_ID0);   // ← 就是我们的 SYNC-2
  for (int i = 0; i < ave_tmp; ++i) { dstLocal.SetValue(i,0); }
  ```

**⇒ 直接结论**：本工程的 `op_kernel/CMakeLists.txt`（`work\w646\pkgB1\op_kernel\CMakeLists.txt`，15 行，**全篇没有 `--cce-auto-sync`**）走默认值 = `on` ⇒ **毕昇编译器会把「`PIPE_V` 写 → `GetValue` 读」和「`SetValue` 写 → `PIPE_V` 读」这两类依赖自动补上。** 因此：

- **不存在**「手工删掉一个必需的 `V_S` 导致数据竞争」这条路——必需的同步由编译器兜底。
- **同时**也意味着：**任务书里「hostsim 全绿不能证明删同步安全」这个担忧，虽然对 hostsim 成立，但对真机并不成立**；真机的安全性由编译器保证，而不是由这份 diff 保证。
- **⚠️ 这一条同时是收益侧的风险**：因为「源级同步计数」≠「真机 `WAIT_FLAG` 条数」，§7 必须给出**编译期一次读数**的方法来确认真机到底插了几条（官方给了 `--cce-auto-sync-log=`）。

### 2.2 `cf` 的两个域：逐点判决

| # | 位置（基线） | 位置（`var_pA_safe`） | 域 | 判决 | 机制 |
|---|---|---|---|---|---|
| C1 | `:4024` `cf = -0.5f * tauU * tauU * GetValue(R0)` | 不存在 | **标量域** | 删除 | 三处拼接全部搬进矢量域（见 C3–C6） |
| C2 | `:4027 cfS = -cf` | `:4049 Muls(Lane[sCfS], Lane[sCfS], -1.0f, 1u)` | **GPR 取负 → 矢量取负** | 🟢 | `-1.0f` 是精确可表示且为 2 的幂，`fl(-x) = -x` 恒等 ⇒ 逐位同值（`[推导]`） |
| C3 | `:4028 Muls(Sm[T3], Sm[P0], tauS, np)` | `:4053 Mul(Sm[T3], Sm[P0], Lane[sBC], np)`，`laneBC` 由 `:4052 Gather(Lane[sBC], Lane[sTauS], LaneU[sZT], 0u, np)` 从 `Lane[sTauS]` 广播 | **矢量→矢量** | 🟢 | 生产者 `Muls(Lane[sTauS],…)` 在变体 `:3949`（`PIPE_V`），消费者 `Gather` 在变体 `:4052`（`PIPE_V`）⇒ **同流水、程序序**，无需同步。`Muls(dst,src,s)` ≡ `Mul(dst,src,bcast(s))` 逐位（`[推导]`） |
| C4 | `:4029 Axpy(Sm[T3], Sm[tA+k*pad], cfS, np)` | `:4055 Mul(Lane[sY], Sm[tA+k*pad], Lane[sBC], np)` + `:4056 Add(Sm[T3], Sm[T3], Lane[sY], np)` | **矢量→矢量** | 🟢 | 同上。`Axpy` 语义 `d[i]=d[i]+s[i]*k`（本工程替身 `shim\kernel_operator.h:564-569` 逐字如此，两次舍入），`Mul`+`Add` 也是两次舍入 ⇒ 逐位同值。**这是 `mk_pA_safe.py` 存在的原因**：原 `MulAddDst`（替身 `:579-586`）在真机上可能被 `ccec` 融合成单次舍入的 FMA（`[查不到]`），故换掉 |
| C5 | —（`cf` 由 `GetValue` 从 UB 取） | `:4048 Mul(Lane[sCfS], Lane[sScr], Sm[R0], 1u)` | **矢量→矢量**（新） | 🟢 **这是本次审计的核心点** | 生产者 `:4044 ReduceSum(Sm[R0], Sm[T3], Sm[P1], np)` 在 `PIPE_V`；消费者 `:4048 Mul(…, Sm[R0], 1u)` 也在 `PIPE_V` ⇒ **同流水 in-order RAW，不需要 `V_S`**。这正是被删掉那对同步的全部内容 |
| C6 | `:4024` 的 `-0.5f * (tauU*tauU)` | `:4046 Mul(Lane[sScr], Lane[sTau], Lane[sTau], 1u)` + `:4047 Muls(Lane[sScr], Lane[sScr], -0.5f, 1u)` | **矢量→矢量** | 🟢 | `Lane[sTau]` 由变体 `:3948 Duplicate(Lane[sTau], tauU, 1u)` 写入（`PIPE_V`），`:3948` 在 `:3946 WaitFlag<S_V>` 之后 ⇒ 标量值已可见。`-0.5f` 为 2 的幂 ⇒ `fl(-0.5*fl(t*t)) = -0.5*fl(t*t)` 精确（`[推导]`），与 C1 的 `fl(fl(-0.5*t)*t)` 同值（`W571y_SYNC_VEC_IMPL.md §2.8` 的证明，本文复核一致） |
| C7 | `tS[k] = tauU`（`:3921`） | **原样保留** | 标量域 | 🟢 | `tauU` 仍进 GPR 数组 `tS`，后扫 `:4148 tk = tS[k]` 走标量域；阶段A 没有把它搬走 |

### 2.3 「`cf` 是否进标量域」的穷举

`[静态分析]` 对基线 `\b(cf|cfS|tauU|tauS)\b` 全文件 grep，命中只有 7 行：`3919, 3921, 4024, 4026, 4027, 4028, 4029`。其中：

- `cf` → 只被 `:4027`（GPR 取负）和 `:4029`（作 `Axpy` 的**立即数实参**）使用；
- `cfS` → 只被 `:4029` 作立即数使用；
- `tauU` → `:3921`（存 GPR 数组，标量域**合法且保留**）、`:4024`、`:4026`；
- `tauS` → `:4028` 作立即数使用。

**⇒ `cf`/`cfS`/`tauS` 三个量在基线里从未有过 UB 侧的存在，也从未进入「数组下标 / 线程内分支 / `SetAddress`」这类真正需要标量值的场合。它们在矢量域闭环。** 对照 SYNC-1 护的 `dk/x0/xn`：`xn` 直接驱动 `:3913 if (xn == 0.0f)` 分支、`dk/x0` 决定 `lead` 与 `tauU` 的数值 ⇒ 这三个**必须**进标量域，`V_S` 不可省。⇒ 这正是 SYNC-3 与 SYNC-1「看起来都是 V→S、其实只有后者必需」的分界线。

### 2.4 阶段A 之后正扫体内还剩什么（逐行清单，变体行号）

| 变体行号 | 指令 | 流水 |
|---|---|---|
| `:3927-3928` | `SetFlag/WaitFlag<V_S>`（= SYNC-1） | — |
| `:3929/:3930/:3931` | `GetValue ×3` | **S** |
| `:3943` | `Duplicate(row_k, 0, k+1)` | V |
| `:3944` | `SetValue(row_k+k+1, lead)` | **S** |
| `:3945-3946` | `SetFlag/WaitFlag<S_V>`（= SYNC-2） | — |
| `:3948/:3949` | `Duplicate(Lane[sTau], tauU, 1u)` / `Muls(Lane[sTauS], …)`（**新增**，借 SYNC-2 的 `S_V`，不新增同步） | V |
| `:3951 … :4060` | `Muls/Duplicate/Gather/MulAddDst/Add/Mul/Muls` 全段 | V |
| `:4062-4064` | `GetValue ×3`（`dS[n-2]/dS[n-1]/eS[n-2]`） | **S** |

**⇒ 变体里的 `PIPE_S` UB 访问只有 3 处：`:3929,:3930,:3931`（在 SYNC-1 之后）与 `:3944`（在 SYNC-2 之前）与 `:4062-4064`。前两处被现有两对同步夹住；第三处见 §5 的 G6。**

---

## 3. `xn == 0` 回退分支的同步安全与命中概率

### 3.1 同步安全：🟢（阶段A 对该分支的影响严格为零）

- 该分支 = 基线 `:3913`：`if (xn == 0.0f) { eS[k] = x0; tS[k] = 0.0f; continue; }`，变体 `:3933` **逐字相同**。
- 它的判定输入 `xn` 来自 `:3911 GetValue(R0)`，**在 SYNC-1 窗口内**；`continue` 之后本迭代**不再有任何 UB 访问**（既没有 `Duplicate` 也没有 `SetValue`）⇒ 不产生任何新依赖，也不需要任何新同步。
- `eS/tS/dS` 在变体里**仍是 GPR 栈数组**（`var_pA_safe` 与基线一样声明 `float dS[64], eS[64], tS[64]`）⇒ 回退值走标量域，**完全不经过 `Lane`**。反证：`[静态分析]` grep 变体，`sXnS/sDS/sES/sTS` 四个槽**各出现 1 次**（只有 `:3865-3877` 的槽表声明），`M1DALineSweepScalarLegacy` **根本不存在** ⇒ `W571y_SYNC_VEC_IMPL.md §2.9` 设计的「整段扫程一次 `V_S` + 回读 `sXnS/sDS/sES/sTS`」**尚未落地**，phase A 与它无关。
- ⇒ **阶段A 不给这个分支引入任何风险，也不消除任何风险。判 🟢，但风险归属于 phase B。**

### 3.2 命中概率：稠密输入 ≈ 0，退化输入 = 1

先把 `xn` 是什么钉清楚（这一点容易被误读）：`:3904 Mul(T1,row_k,row_k,np)` → `:3905 Duplicate(T1, 0.0f, k+2)`（把 `T1[0..k+1]` 清零）→ `:3906 ReduceSum`。所以

```
xn = sqrt( Σ_{j = k+2}^{np-1} row_k[j]² )      —— 副对角线以下「尾巴」的范数
x0 = row_k[k+1]                                 —— 副对角元
```

分两种输入：

| 输入族 | `xn == 0` 何时成立 | 概率 |
|---|---|---|
| **4 个评测形状（稠密、聚簇，即 `i1/i7`(n=16)、`i4/i10`(n=15)、`i5`(n=50)、`i2`(n=64) 的 `cluster` 生成器）** | 需要整段尾巴在 FP32 下**精确**为 0（每项 ≲ 1e-23，或全部恒 0） | `[推导]` **≈ 0**。`[实测]` 8 个小格上 `:3923` 的执行次数 = `:3905` 的执行次数 = **`14 / 13 / 144 / 248`** ⇒ `continue` **一次未取**（`pA_result.json` 的逐格计数） |
| **对角 / 三对角 / 任意带状矩阵** | `k=0` 起尾巴就整段为 0 ⇒ **每一步都命中** | `[推导]` **= 1**。例：输入 `A = diag(d₀,…,d_{n-1})`，`k=0` 时 `row_0 = (d₀,0,…,0)`，尾巴 = 0 ⇒ `xn=0` |

**⇒ 结论**：这个分支**不是死代码**。「`[实测]` 0 次命中」只覆盖了稠密族；如果评测里出现对角/三对角/带状输入，它会 100% 命中 ⇒ **阶段B 绝不可以假设该分支不可达**（这也解释了为什么 `W571y_SYNC_VEC_IMPL.md §2.9` 要专门为它设计回退）。对阶段A 而言这是无成本的信息，但要写进交接。

---

## 4. 跨迭代（`k` → `k+1`）屏障分析

### 4.1 阶段A 之后每个迭代边界还剩几对同步

| | 每轮同步对数 | 明细（按发射顺序） |
|---|---|---|
| **基线 `b86cd8eb`** | **3** | `S_V`(`:3925-3926`) → `V_S`(`:4022-4023`) → 【下一轮】`V_S`(`:3907-3908`) |
| **变体 `a5da8695`** | **2** | `S_V`(变体 `:3945-3946`) → 【下一轮】`V_S`(变体 `:3927-3928`) |

Δ = **−1 对/轮 × (n−2) 轮 = −(n−2) 对**，与 `Δpairs` 完全一致（`15:−13 / 16:−14 / 50:−48 / 64:−62`，四个数字逐格核对通过）。`ΔS_V = 0` 也对：被删的那对是 `V_S`。

### 4.2 跨迭代依赖逐条点名，逐条找到兜底者

| # | 依赖 | 跨流水？ | 谁兜底 | 阶段A 是否改变 |
|---|---|---|---|---|
| X1 | 第 `k` 轮 `:4031/:4033 M1DRowUpd` 矢量写 `row_{k+1}…`（含 `(k+1,k+1)`、`(k+1,k+2)`）→ 第 `k+1` 轮 `:3909 GetValue(tA+(k+1)*pad+(k+1))`、`:3910 GetValue(…+k+2)` | **V→S** | 第 `k+1` 轮的 `:3907-3908 V_S`（排空**全部**在飞矢量指令，含前一轮的 `M1DRowUpd`） | ❌ 不变（SYNC-1 保留） |
| X2 | 第 `k+1` 轮 `:3906 ReduceSum` 写 `R0` → 同轮 `:3911 GetValue(R0)` | **V→S** | 同轮 `:3907-3908 V_S`（`:3906` 在 `:3907` **之前**发射 ⇒ 被同一次排空覆盖） | ❌ 不变 |
| X3 | 第 `k` 轮 `:3911 GetValue(R0)` 标量读 → 第 `k` 轮 `:4021 ReduceSum` **矢量写同一个 `R0`**（WAR） | **S→V** | 第 `k` 轮 `:3925-3926 S_V` 的 `WaitFlag`：标量走到 `:3925` 时，`:3913` 的 `if (xn==0.0f)` 分支**必须已经拿到 `:3911` 的 load 结果** ⇒ 该读已落定 ⇒ 此后矢量写 `R0` 安全 | ❌ 不变（SYNC-2 保留） |
| X4 | 第 `k` 轮 `:3924 SetValue(row_k+k+1, lead)` 标量写 → 同轮 `:4031/:4033` 矢量读 `row_k` | **S→V** | 同轮 `:3925-3926 S_V` | ❌ 不变 |
| X5 | 第 `k` 轮 `:4021 ReduceSum` 写 `R0` → 同轮 `:4024 GetValue(R0)` | **V→S** | 基线：`:4022-4023 V_S`。**变体：该读被删除，`R0` 的新消费者 `:4048 Mul(…, Sm[R0], 1u)` 在 `PIPE_V`** | ✅ **这是被删的那一条，且它不再需要兜底** |
| X6 | `Lane[sScr]/sCfS/sBC/sY` 等新增暂存跨迭代残留？ | — | **无跨迭代活状态**：`[静态分析]` 变体逐行核对，每个槽都在同一轮内「先写后读」；`xn==0` 的 `continue` 会跳过 `sTau/sTauS` 的写，但该路径**根本不读它们** ⇒ 残留值不被消费。`Lane[sOne]`/`LaneU[sZT]` 是每矩阵一次写的常量（变体 `:3919/:3920`） | 🟢 |

### 4.3 `ReduceSum` 会不会自己插一个 `V_S`？

**不会。** `AscendC::ReduceSum` 是一条 `PIPE_V` 指令（它不是同步原语，也不带 `__inout_pipe__(S)`）。`[静态分析]`：基线与变体里 `ReduceSum` 的三处调用（`:3906`、`:4021`、后扫无）前后都没有它自己生成的同步行。

但要区分两件事：

- **`ReduceSum` 自身**：不产生任何同步；
- **「`ReduceSum` 的结果被 `GetValue` 读」这条依赖**：在 `--cce-auto-sync=on`（本工程默认，§2.1）下，**毕昇编译器会强制插一对 `V_S`**。也就是说，即便有人把 `:3907-3908` 也删掉，真机依然有一对 —— **手写同步只影响「源级计数」，不影响「真机是否安全」，也未必影响「真机条数」**。

**⇒ 这条事实有两个后果，必须同时写进交接**：
1. **安全性**：删同步不可能是 WA 的原因（编译器兜底）。
2. **收益性**：`Δpairs = −(n−2)` 是**源级**数字，**不能**直接换算成真机 `WAIT_FLAG` 条数。要拿真机条数，必须看 §7.1 的编译期读数。

### 4.4 变量生命周期核算（`R0` / `T1` / `T3` / `P0` 的复用）

| 缓冲 | 本轮第一次写 | 本轮最后一次读 | 跨轮冲突 | 判 |
|---|---|---|---|---|
| `R0` | `:3906 ReduceSum`（写） | 变体 `:4048 Mul`（读） | 与 `:4250 SG=R0` 的**别名**（后扫之后才用，是另一段生命期） | 🟢 |
| `T1` | `:3904 Mul` | `:3906 ReduceSum` | 无 | 🟢 |
| `T3` | `:4028 Muls` | `:4033 M1DRowUpd`（`coefBase=T3+k+1`） | 下一轮 `:4028` 重写 ⇒ WAR 由「同流水 in-order」兜住 | 🟢 |
| `P0` | `:3918 Duplicate` | `:4028 Muls` | 下一轮 `:3918` 重写 ⇒ 同上 | 🟢 |

---

## 5. 分级判决表（逐点 🟢/🟡/🔴）

| # | 判决对象 | 位置 | 级别 | 依据（机制，不是「应该没事」） |
|---|---|---|---|---|
| G1 | 删除 `:4022-4023` 这对 `V_S`（执行 `n−2` 次） | 基线 `:4022-4023` | **🟢 安全** | (a) 唯一消费者 `:4024` 已消失，`R0` 不再有任何 `PIPE_S` 消费者；(b) 新消费者 `:4048 Mul`(变体) 与生产者 `:4044 ReduceSum`(变体) 同属 `PIPE_V` ⇒ in-order RAW；(c) `cce-auto-sync=on` 由编译器兜底（§2.1） |
| G2 | `cf` 从标量域搬到矢量域（C1–C7 全链） | 变体 `:4045-4055` | **🟢 安全** | §2.2–§2.3：双向消费都在 `PIPE_V`；`cf/cfS/tauS` 在基线里从未进标量域 |
| G3 | 新增 `:3948-:3949`（`Duplicate(Lane[sTau],…)` / `Muls(Lane[sTauS],…)`）插在 `:3946 WaitFlag<S_V>` 之后 | 变体 `:3948-3949` | **🟢 安全** | 借既有 `S_V` 之后的位置：`tauU` 是 GPR 值（`:3939` 算出，`:3945` 前已定），把它写进 `Lane` 是**标量→矢量**方向的写，而 `S_V` 的 `WaitFlag` 已经让矢量流水停在标量同步点之后 ⇒ 写入次序合法；且这两条是**矢量写**，不产生新的跨流水依赖 |
| G4 | `Gather(Lane[sBC], Lane[sTauS]/Lane[sCfS], LaneU[sZT], 0u, np)` 全零偏移广播 | 变体 `:4050,:4052` | **🟡→🟢（有同文件先例）** | 同文件 `:3257`（`M1DRowUpd` 内）已经在用「每组 8 个偏移全相同」的 `Gather` 广播表 `SmU[tCoef8]`（由 `:3200/:3206` 的 `Duplicate` 写入，值形如 `4*j, 4*j, …`），该模式**已在盘上跑过 `12/12 Pass`** ⇒「`Gather` 用重复偏移做广播」这一形态有真机先例，不是新引入的未验证机制。剩余未证的是「偏移**全为 0**」这一极端值 ⇒ 见 §8 U4 |
| G5 | `Mul/Muls/Add` 的 `count = 1u`（单元素矢量链） | 变体 `:4046-4049` | **🟢** | 同文件 `:3929/:3954` 等处已有 `np` 可小到 1 的调用路径；`calCount ≥ 1` 合法。且 `:3948 Duplicate(…,1u)` 已经是单元素写 |
| G6 | 基线 `:4036-4038` 三句 `GetValue` 紧跟矢量 `M1DRowUpd`，**手写同步 = 0** | 基线 `:4036-4038` / 变体 `:4062-4064` | **🟢（但必须记档）** | 这一段**不是阶段A 造成的**，两个版本逐字相同。它在真机上的正确性来自 `cce-auto-sync=on` 的编译器插入（§2.1 官方日志样例第 1 行就是这个模式）。**⇒ 它有两条价值：(i) 它是「基线 `12/12 Pass` 不能证明手写同步图完备」的直接物证；(ii) 它是「编译器确实在替我们插 `V_S`」的独立旁证** |
| G7 | 阶段A 之后正扫体内「标量窗口」是否仍完整 | 变体 `:3927`–`:3946` | **🟢** | 变体全部 `PIPE_S` UB 访问只有 `:3929/:3930/:3931`（SYNC-1 之后）与 `:3944`（SYNC-2 之前）。**窗口 = [`WaitFlag<V_S>` 变体 `:3928`, `SetFlag<S_V>` 变体 `:3945`]，两处标量访问全在窗口内**，且窗口本身没被改动 |
| G8 | `tLane` 5632 B 的 UB 预算 | 变体 A-1/A-2/A-6 + 基线 `:6171` 守卫 | **🟡 未证实（唯一会让整格静默归零的项）** | `:6171` 一旦判超，算子**直接 `return`、不写输出** ⇒ 该格 `WA` ⇒ `latest` 模式下顶掉最佳分。`[实测]` 80 格 + 16 格全部逐位命中 ⇒ 守卫**从未触发**，故本地口径下 `M1DALineFloats(n) + 1408` 仍在 `EIGH_UB_USABLE = 188416` 以内。剩余未知：真机 tiling 的 `EIGH_UB_USABLE` 是否与该常量同值。**可白拿 1536 B 的硬化手段见 §6.3** |
| G9 | `laneFloats = 1408` 是否必要 | 变体 A-2 | **🟡 可缩到 1024** | `[静态分析]` 变体槽表 `:3865-3877`：被真正用到的最高槽是 `sOne = 960..1023`（`sXnS=1216`、`sXnS=1280`、`sDS/sES/sTS/sMK` 全部零使用）⇒ **1024 个 float 就够**，可少占 1536 B |
| G10 | `M1DALineRbM` 的预算常数是否跟着 `tLane` 一起减 | 基线 `:3076`（`room = (ubf - base - 5376 - vst) / (4*vst+8)`） | **🟡 潜在耦合，本次无实害** | A-6 只给 `:6171` 的守卫加了 `+1408`，**没有**给 `:3076` 的 `5376` 预备量加。`[推导]` 逐格手算：`n=64` 时 `room` 由 `55` 变 `49`，但 `m` 两步取整后**都落在 `48`** ⇒ `mr` 不变、`M1DALineRbFloats` 不变、`M1DALineFloats` 不变 ⇒ **本次零影响**。若将来有形状让 `mr` 跨过 4 的台阶，这里会静默超支（由 `:6171` 兜住，但结果是 `WA` 不是报错） |
| G11 | hostsim 的「全绿」能否当证据 | `shim\kernel_operator.h:500-516` | **🔴 不能用** | `PipeBarrier` 是 `{}`，`SetFlag/WaitFlag` 只加计数器（语义空操作）⇒ 本地漏同步**永远静默**。`[实测]` `var_pA_safe` 16/16 逐位全等只证明**算术改写**安全。**这条不是阶段A的新问题，是整条流水线的结构性盲区**，但正因为如此，本文的 G1 判决**完全建立在机制推导 + 官方编译器行为上，没有借 hostsim 的绿** |
| G12 | 后扫 `:4147-4245` 的零同步是否可作为范式 | 基线 `:4147-4245` | **🟢（但只能当「性质范式」）** | §1.3：后扫的零同步源于「它没有 V→S 依赖」，不是源于「扫程不需要同步」。**不能拿它逐点对标**，只能拿它证明「纯 `PIPE_V` 段体内零同步是已被真机接受的形态」 |

---

## 6. 总体判决与最小可提交子集

### 6.1 判决

> **`var_pA_safe` 可以作为下一次提交。同步删除这一项判 🟢，且这个 🟢 不依赖 hostsim 的任何绿色。**

三条独立理由，任意一条成立即足以排除「删同步 ⇒ 数据竞争 ⇒ `WA`」：

1. **依赖消失**：SYNC-3 的唯一消费者 `:4024 GetValue(R0)` 被整条删除；该迭代体内 `R0` 不再有任何 `PIPE_S` 访问 ⇒ 跨流水依赖不存在 ⇒ 不需要同步。
2. **同流水**：`R0` 的新消费者（变体 `:4048 Mul`）与生产者（变体 `:4044 ReduceSum`）同属 `PIPE_V`，同流水程序序保证 RAW。
3. **编译器兜底**：`--cce-auto-sync=on` 是本工程构建范式的默认值（`[官方]`，§2.1），毕昇编译器对「`PIPE_V` ↔ `PIPE_S` 双向」自动插同步 ⇒ 「删掉必需的 `V_S`」这个失效模式**在结构上不可能发生**。

**同时要说清代价侧的风险**（这三条都不是正确性，但都会影响分数）：

| 风险 | 后果 | 级别 |
|---|---|---|
| 源级 `Δpairs = −(n−2)` ≠ 真机 `WAIT_FLAG` 减少量（编译器可能本来就插了等价的一对） | **收益可能显著小于 `+1.78~10.62`**；若收益 ≈ 0 且 `Mul`+`Add` 比 `Axpy` 多一条指令，`latest` 模式下会**顶掉现有最佳分** | 🟡 需 §7.1 一次编译期读数确认 |
| `tLane` 5632 B 撑 UB 预算 | 超了 ⇒ `:6171` 守卫 `return` ⇒ 整格 `WA` ⇒ 0 分 | 🟡 可白拿 1536 B 化解（§6.3） |
| `Gather` 全零偏移广播 | `[未证实]`，但有同文件重复偏移先例 | 🟢→🟡 |

### 6.2 最小可提交子集

阶段A 是**一个不可再分的整体**（`A-1..A-6` 是缓冲/签名改造，`S-1/A-7..A-13` 是 `cf` 链）。理由：

- 只提交 `A-1..A-6 + S-1`（分配 `tLane` 但不改 `cf`）：UB 白涨 5632 B、同步一对不删 ⇒ **纯亏**。
- 只提交 `A-7..A-13`（改 `cf` 但不分配 `tLane`）：编不过。
- **⇒ 最小可提交子集 = 完整的 `var_pA_safe`，一个字节都不要再拆。**

**如果要把风险压到最低，唯一正确的做法是「同一次提交里顺带做 §6.3 的两处无损硬化」，而不是拆包分几次提交**（`latest` 模式下每次提交都是一次不可撤销的顶替）。

### 6.3 两处无损硬化（建议，均不改变任何数值语义）

| # | 改动 | 收益 | 风险 |
|---|---|---|---|
| H1 | `laneFloats` 由 `1408` 降为 **`1024`**（`mk_phaseA.py` 的 A-2 与 A-6 里各改一个常量；`EIGH_UB_USABLE` 侧的 `+1408` 同步改成 `+1024`） | **UB 少占 1536 B**，`n=64` 的余量从 ≈3744 B 抬到 ≈5280 B，直接化解 G8 | 零：`[静态分析]` 变体槽表最高被用到 `sOne=1023`，`sXnS/sDS/sES/sTS/sMK` 全为零使用 |
| H2 | 顺手删掉零使用槽 `sXnS/sDS/sES/sTS/sMK`（它们是为 phase B 预留的） | 槽表更短、可读性 | 零：`[静态分析]` 每个符号在变体里只出现 1 次（纯声明） |

**⇒ 若 H1+H2 落地，`var_pA_safe` 的 🔴/🟡 项就只剩「真机收益量级」一条，那条只能用 §7.1 的编译期读数回答，不需要板。**

---

## 7. 本地独立验证建议

### 7.1 【首选｜编译期即可判定｜零风险｜需要一台有 CANN 的机器】

官方给了**直接看编译器插了哪些同步、插在哪一行**的开关（`[官方]`，`key_features.md` §「毕昇编译器自动同步日志」）：

```
--cce-auto-sync-log=<文件>
```
必须同时加 `-g`（取行号）。对本工程，加在 `op_kernel/CMakeLists.txt` 里：

```cmake
add_ops_compile_options(ALL OPTIONS -g --cce-auto-sync-log=/tmp/sync_pkgB1.txt)
```

**判据（三问三答，全部可用一次编译回答）**：

| # | 问题 | 怎么读日志 | 结论 |
|---|---|---|---|
| Q1 | 基线 `:4024 GetValue(R0)` 前面，编译器有没有插 `SetFlag/WaitFlag`？ | grep 日志里 `linalg_eigh.cpp:4024` 或紧邻行号的 `line before insert sync : SetFlag<HardEvent::V_S>` | **有** ⇒ 手写 `:4022-4023` 与编译器插入**重复**，删它是净赚；**没有** ⇒ 手写的那对是唯一排空，删它同样净赚（依赖已消失）。**两种情形都支持提交** |
| Q2 | 变体（`var_pA_safe`）在 `cf` 链那几行（`:4044-4055`）附近，编译器还插不插 `V_S`？ | 同上 | **不插** ⇒ 证明「同流水无需同步」这条推理与编译器的判定一致（这是对本报告 §2 的**直接外部验证**） |
| Q3 | 变体 `:4062-4064` 那三句 `GetValue` 前，编译器有没有插 `V_S`？ | 同上 | **有** ⇒ 证实 G6（基线那三句的缺口由编译器补），**同时说明基线的 `12/12 Pass` 不能当手写同步图的证明** |

**这是把「整份方案里最危险的未证实项」变成「一次编译」的唯一手段，且不消耗任何提交次数。** 本机做不了（`[查不到]`：无 CANN、无 `ccec`/`bisheng`，已验证），必须交给团队。

### 7.2 【次选｜本机即可做｜直接检测漏同步】

`[实测]` 的 hostsim 之所以证明不了同步问题，是因为替身的 `SetFlag/WaitFlag` 是空操作。**但这个空操作可以改掉。** 最小改动版「脏字检测器」：

在 `ref\research\divsqrt_probe\shim\kernel_operator.h` 里加三个钩子（该文件是本地替身，可以自由改）：

```cpp
// ---- [RACE] 矢量写代次 / 排水代次（只在本机替身里生效）
static uintptr_t g_ubBase = ~(uintptr_t)0;
static uint32_t  g_vecEpoch = 0, g_drained = 0;
static inline uint32_t* HsDirty() { static uint32_t a[65536] = {0}; return a; }
static inline int64_t HsW(const void* p) {
    return (int64_t)(((uintptr_t)p - g_ubBase) / 4u); }
static inline void HsMarkV(const void* p, uint32_t cnt) {          // 矢量写：打脏标
    const uint32_t e = ++g_vecEpoch;
    for (uint32_t i = 0; i < cnt; ++i) HsDirty()[HsW((const T*)p + i)] = e;
}
```
  - de-dup：在 `HsUbRegister`（`:371`）里把 `g_ubBase` 记成各 `TBuf` 基址的最小值；
  - 在**会写 `dst` 的**矢量原语各加一行 `HsMarkV(HsRaw(dst), count)`：至少要覆盖本审计用到的 `Mul(:530)/Muls(:565)/Add(:521)/Duplicate(:542)/ReduceSum/Gather/MulAddDst(:579)/Axpy(:564)`（约 8 处，机械插入）；
  - `WaitFlag<HardEvent::V_S>`（`:513-516` 那一族）里加 `g_drained = g_vecEpoch;`；
  - `LocalTensor::GetValue`（`:336`）里加
    ```cpp
    const int64_t w = HsW(p_ + off);
    if (HsDirty()[w] > g_drained) {
        fprintf(stderr, "\n[RACE-V] scalar read of vector-written word: off=%lld\n", (long long)off);
        HsRaceCount()++;                       // 软计数，不 abort，才能一次跑完统计
    }
    ```
  - 反向（`SetValue` → 矢量读）同样加一个 `g_scalarEpoch`，在所有**读 `src` 的**矢量原语里检查，检出 `[RACE-S]`。

**判据（可判定、无需板）**：

| 跑什么 | 期望 | 含义 |
|---|---|---|
| 基线 `b86cd8eb` | `[RACE-V]` 命中集合 = **恰好 `:4036/:4037/:4038` 三处**（其余为 0） | 检测器**有牙**，且它独立复现了 §5 G6 的发现 ⇒ 检测器可信 |
| `var_pA_safe` | `[RACE-V]` / `[RACE-S]` 命中集合 **与基线完全相同（Δ = ∅）** | **⇒ 这次删除没有新增任何「标量读矢量写、且无排水」的点** —— 这就是本机对 G1 的**直接**证明 |

**⚠️ 必须说清「什么方法没用」**：单纯在每处 `GetValue` 上打 `linalg_printf` 再与基线对比**毫无用处** —— 替身是顺序语义，打出来的永远是「写之后」的正确值，即使真机上会竞争也一样。**必须让替身自己记住「这个词有没有被未排水的矢量写过」，才能检出。**

### 7.3 【第三选｜本机即可做｜不改替身】

纯静态复核脚本：对 `M1DALineSolve` 的循环体按发射顺序切分成 `[V]` / `[S]` 两类事件，断言
1. 每个 `[S]` 的 UB 访问都被 `WaitFlag<V_S>`（前）与 `SetFlag<S_V>`（后）夹住；
2. 每个读 `[S]` 写过的词的 `[V]` 事件都在一个 `S_V` 之后；
3. 每个读 `[V]` 写过的词的 `[S]` 事件都在一个 `V_S` 之后。

⇒ 对基线应报 **1 处违例**（`:4036-4038`），对变体应报 **同一批、不多不少**。这套判定与 §7.2 等价，好处是不需要编译。

---

## 8. 未证实清单（按危险度）

| # | 未证实项 | 危险度 | 为什么未证实 | 怎么证 |
|---|---|---|---|---|
| U1 | 真机上 `ΔWAIT_FLAG` 是否真的减少 | **🔴 决定收益量级（不是正确性）** | 本机只有源级计数；`cce-auto-sync=on` 会自行插同步，源级 ≠ 真机 | §7.1 的 `--cce-auto-sync-log`；或 `msopprof` 的 `core*_instr_exe.csv` 数 `WAIT_FLAG` |
| U2 | `tLane` 5632 B 在真机 tiling 下是否仍满足 `EIGH_UB_USABLE` | **🔴 失败模式是整格 `WA`（不是变慢）** | `:6171` 守卫的失败路径是静默 `return`；`[实测]` 只是本地口径下没触发 | §6.3 H1 直接把余量抬 1536 B；或打印 `:6171` 左值 |
| U3 | `M1DALineRbM` 的 `5376` 预备量未随 `tLane` 一起减 | 🟡 本次逐格手算 `mr` 不变（`n=64`：`room=55→49`，`m` 都是 `48`）⇒ 零实害 | 只核了 `n∈{15,16,50,64}` | 全 `n∈[1,64]` 扫一遍 `mr` |
| U4 | `Gather` 的偏移表**全 0** 在真机上是否被接受 | 🟡 | 同文件只有「每组 8 个相同偏移」的先例（`:3257`），不是全 0 | 上板一次；或改成 `Duplicate` + `Mul`（多一条指令但零未知） |
| U5 | `Mul/Muls/Add` 的 `count=1` 真机路径 | 🟡 | 本地替身不区分 | 上板一次（与 U4 同一次） |
| U6 | `ccec` 是否把 `x0*x0 + xn*xn` 收缩成 FMA | 🟡 与阶段A 无关（`mk_pA_safe.py` 已把 `MulAddDst` 换成 `Mul`+`Add`） | 本机 `x86-64` 无 `-mfma`，测不出 `ccec` | 上板 |
| U7 | 真机 `vrec`/`vsdiv` 的舍入 | 🟡 阶段A 未改这条路径 | 同上 | 上板 |
| U8 | 基线 `:4036-4038` 的缺口在真机上由编译器补 | 🟢 由 §2.1 官方日志样例直接支持 | 未直连看到本工程的真实日志 | §7.1 Q3 |
| U9 | `cce-auto-sync` 是否与手写同步**去重** | 🟡 只影响「删了到底省几条」，不影响安全 | 官方文档未表态 | §7.1 Q1/Q2 的日志条数差 |

---

## 9. 参考行号索引

### 9.1 取证对象（只按 md5 指认）

| 对象 | 路径 | 大小 | md5 | 行数 |
|---|---|---|---|---|
| **基线** | `D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp` | **272 575 B** | **`b86cd8ebb3b0f99c0c34ebd1340d87e1`** | 6 519 |
| **阶段A 变体** | `D:\cann2026\ref\research\divsqrt_probe\var_pA_safe\linalg_eigh.cpp` | 274 687 B | `a5da86959d796f9ee0511f45204536b6` | — |
| 负对照（只在 §8 提及） | `var_pA_bad` | — | `b5ecdbd02ad258757ee5a47428687ec1` | — |

> ⚠️ 任务书说基线「约 7655 行」，**实际是 6 519 行**（`read` 工具逐行确证）。本文所有行号都是 `read` 出来的真实行号，不是按字符数估的。

### 9.2 正扫（基线）

| 行号 | 内容 |
|---|---|
| `:3818` | `inline void M1DALineSolve(...)` 声明 |
| `:3825-3863` | 缓冲偏移表：`tA=0, tZ=n*pad, tV=2*n*pad+8, TVP=T1, T3=T1+pad, CU, CD, R0=CD+pad, P0…S6B, RBR/RBC/RBD/RBV/RBP, RB8, PAY, TAB` |
| `:3834` | `const bool leadFold = (k621Lead && (n <= 16));` |
| `:3867` | `float dS[64], eS[64], tS[64];`（**GPR 栈数组**） |
| `:3894-3900` | `M1DRowBatchInit(...)` 两分支（`:3895`、`:3897`） |
| **`:3902`** | **`for (int64_t k = 0; k + 2 < n; ++k) {`** |
| `:3904` | `Mul(T1, row_k, row_k, np)` |
| `:3905` | `Duplicate(T1, 0.0f, k+2)` ← **尾范数从 `k+2` 起算**（§3.2 的关键） |
| `:3906` | `ReduceSum(R0, T1, P3, np)` |
| **`:3907-3908`** | **SYNC-1：`SetFlag/WaitFlag<V_S>`** |
| `:3909/:3910/:3911` | `GetValue(tA+k*pad+k)` / `GetValue(…+k+1)` / `GetValue(R0)` |
| `:3913` | `if (xn == 0.0f) { …continue; }` |
| `:3919` | `tauU = sg / (tn * lead)` |
| `:3921` | `tS[k] = tauU;` |
| `:3923` | `Duplicate(Sm[tA+k*pad], 0.0f, k+1)` **[V]** |
| `:3924` | `Sm.SetValue(tA+k*pad+k+1, lead)` **[S]** |
| **`:3925-3926`** | **SYNC-2：`SetFlag/WaitFlag<S_V>`** |
| `:3928-3958` | n≤16 分支（`:3929 Muls(P0+3*pad, row_{k+1}, lead, np)`、`:3938 Gather(RBD, row_k+k+2, SmU[RBC], 0u, cg*pad)`、`:3948/:3953 MulAddDst`） |
| `:3959-4004` | n>16 分支（`:3965 Muls(P0+(yw-1)*pad, row_{k+1}, lead, np)`） |
| `:4009-4016` | `Add` 折半树 |
| `:4018` | `Duplicate(P0, 0.0f, k+1)` |
| `:4020` | `Mul(T3, row_k, P0, np)` |
| `:4021` | `ReduceSum(R0, T3, P1, np)` |
| **`:4022-4023`** | **SYNC-3：`SetFlag/WaitFlag<V_S>` ← 阶段A 唯一删掉的一对** |
| **`:4024`** | **`const float cf = -0.5f * tauU * tauU * Sm.GetValue(R0);` ← SYNC-3 的唯一消费者** |
| `:4026` | `tauS = -tauU` |
| `:4027` | `cfS = -cf` |
| `:4028` | `Muls(T3, P0, tauS, np)` |
| `:4029` | `Axpy(T3, row_k, cfS, np)` |
| `:4031` | `M1DRowUpd(Sm, Sm, SmU, tA+(k+1)*pad, pad, T3, tA+k*pad+k+1, 1, n-k-1, pad, …)` |
| `:4033` | `M1DRowUpd(…, tA+k*pad, T3+k+1, 1, n-k-1, …)` |
| `:4035` | `}`（循环结束） |
| **`:4036-4038`** | **`GetValue` ×3（`dS[n-2]`, `dS[n-1]`, `eS[n-2]`）—— 手写同步 0 处** |
| `:4045` | `if (n >= kSturmMinN && M1DSturmNeed(n) <= M1DALineInvitFloats(n))` |
| `:4062`/`:4071`/`:4074` | `fastIt=false` / `M1DSturmMultiSec` / `M1DSmallQL(...,false)` |
| `:4097/:4101/:4079/:4105/:4114` | `M1DInvitKmax` / `M1DALineInvit` / `M1DALineInvitOrth` / `M1DSmallQL(...,true)` |
| `:4114-4133` | `Vp` 的 `TransDataTo5HD` + `PipeBarrier<PIPE_V>`（`:4131`） |
| **`:4135-4136`** | **两扫之间唯一的 `V_S`** |
| **`:4137-4138`** | **两扫之间唯一的 `S_V`** |

### 9.3 后扫（基线）

| 行号 | 内容 |
|---|---|
| **`:4147`** | **`for (int64_t k = n - 3; k >= 0; --k) {` ← 体内 0 对同步** |
| `:4148` | `const float tk = tS[k];`（GPR 数组） |
| `:4149` | `if (tk == 0.0f) continue;` |
| `:4152` | `Duplicate(Sm[PAY], 0.0f, 4*vst)` |
| **`:4153-4154`** | `Muls(Sm[PAY+3*vst], Vp[(k+1)*vst], Sm.GetValue(tA+k*pad+k+1), np)` ← **读标量写的位置** |
| `:4162` | `Gather(Sm[RBD], Sm[tA+k*pad+k+2+done], SmU[RBC], 0u, cg*vst)` |
| `:4172/:4177` | `MulAddDst(sPAY, Vp[vRow], Sm[rbo], …)` |
| `:4187/:4189` | `Duplicate(Sm[PAY], 0, …)` |
| **`:4190-4191`** | `Muls(Sm[PAY+(yw-1)*vst], Vp[(k+1)*vst], Sm.GetValue(tA+k*pad+k+1), np)` ← **同上** |
| `:4237` | `Add(Sm[PAY], Sm[PAY], Sm[PAY+g*vst], np, …, rF)`（`yw` 折半树） |
| `:4242` | `Muls(Sm[T3], Sm[tA+k*pad], -tk, np)` |
| `:4243` | `M1DRowUpd(Vp, Sm, SmU, (k+1)*vst, vst, PAY, T3+k+1, 1, n-k-1, rbSpan, …)` |
| `:4245` | `}` |
| `:4247` | `Wt.SetValue(i, dS[ord[i]])` |
| `:4250-4252` | `SG = R0` 别名 + `SetFlag/WaitFlag<S_V>` |

### 9.4 被调函数与常量（基线）

| 行号 | 内容 |
|---|---|
| `:2779/:2780` | `kSmallUb=true` / `kSmallUbMaxN=64` |
| `:2783` | `M1DSmPad(n) = ((n+7)/8)*8` |
| `:3023/:3025/:3028/:3030/:3031` | `kSmallALine=true` / `k621Lead=true` / `k621Rep=true` / `kSmallALineMaxN=64` / `kSmallALineIter=40` |
| `:3035` | `M1DALineRows(n) = ((n+15)/16)*16` |
| `:3042-3046` | `M1DALineVpUse` |
| `:3048-3058` | `M1DALineS6M` / `M1DALineS6Floats` |
| `:3061` | `M1DALineYw(n)`：`16` if `n==64`，`8` if `n==50`，else `4` |
| `:3063-3065` | `M1DALineInvitFloats(n) = 3*n*Rows(n) + 8*SmPad(n)` |
| `:3067-3083` | `M1DALineRbM(n)`；**`:3076` 的 `- 5376` 预留量（见 G10）** |
| `:3085-3088` | `M1DALineRbFloats` |
| `:3090-3097` | `M1DALineFloats` |
| `:3099` | `M1DAHyp(a,b) = SqrtScalar(a*a + b*b)` |
| `:3101-3103` | `M1DS0VecMirror` |
| `:3105-3176` | `M1DS0FillUb`（`:3156 V_S`、`:3165 V_S`、`:3173 S_V`） |
| `:3177-3234` | `M1DRowBatchInit`（末 `:3211 S_V`；`:3200/:3206 Duplicate(SmU[tCoef8],…,8u)`） |
| `:3235-3273` | **`M1DRowUpd` —— 纯矢量（`Gather` + `MulAddDst`），无标量 UB 访问** |
| **`:3257`** | **`Gather(Sm[tCoefD], Sm[coefBase + j*coefStride], SmU[tCoef8], 0u, mc*8)` ← G4 的「重复偏移广播」先例** |
| `:3293-3296` | `M1DSmallQL(..., event_t evS, bool withZ)`；`:3298-3305` 的 `if (withZ)` 里才有 `V_S`/`S_V` |
| `:3300-3304` | `M1DSmallQL` 的 `V_S`(`:3300-3301`) / `S_V`(`:3303-3304`) |
| `:3643` | `kSturmMinN = 49` |
| `:6130` | `const bool aLine = kSmallALine && (n >= 1) && (n <= kSmallALineMaxN);` ⇒ **`n ≤ 64` 只有 `M1DALineSolve` 一条路** |
| `:6169` | `smFloats = aLine ? M1DALineFloats(n) : …` |
| **`:6171`** | **UB 预算守卫：超了直接 `return`（不写输出 ⇒ 该格 `WA`）** |
| `:6242` | `Sm.GetSize() < M1DALineFloats(n)` 的二次守卫 |
| `:6276` | `M1DALineSolve(Sm, SmU, Q, W, gA, gV, n, uplo);` 调用点 |

### 9.5 阶段A 变体（`a5da8695`）

| 行号 | 内容 |
|---|---|
| `:3818-3824` | 签名新增 `LocalTensor<float>& Lane, LocalTensor<uint32_t>& LaneU` |
| **`:3865-3877`** | **`Lane` 槽表**：`sY=0, sQ=64, sXn=128, sTn=192, sSg=256, sBeta=320, sLead=384, sDen=448, sTau=512, sTauS=576, sCfS=640, sScr=704, sBC=768, sZT=832, sMK=896, sOne=960, sDS=1024, sES=1088, sTS=1152, sXnS=1216, sXnS=1280`；`laneFloats = 1408` |
| `:3919` | `Duplicate(Lane[sOne], 1.0f, 64u)`（每矩阵一次；**本次零使用**） |
| `:3920` | `Duplicate(LaneU[sZT], 0u, np)`（每矩阵一次，供广播 `Gather` 用） |
| **`:3927-3928`** | = 基线 `:3907-3908`（SYNC-1，保留） |
| **`:3944`** | `SetValue(tA+k*pad+k+1, lead)` |
| **`:3945-3946`** | = 基线 `:3925-3926`（SYNC-2，保留） |
| **`:3948-3949`** | **新增 `Duplicate(Lane[sTau], tauU, 1u)` / `Muls(Lane[sTauS], Lane[sTau], -1.0f, 1u)`（借既有 `S_V`，不新增同步）** |
| **`:4044`** | `ReduceSum(Sm[R0], Sm[T3], Sm[P1], np)` |
| **`:4045-4046`** | `// [阶段A] SYNC-3 整对已删除；cf 走全矢量链` / `Mul(Lane[sScr], Lane[sTau], Lane[sTau], 1u)` |
| `:4047` | `Muls(Lane[sScr], Lane[sScr], -0.5f, 1u)` |
| **`:4048`** | **`Mul(Lane[sCfS], Lane[sScr], Sm[R0], 1u)` ← `cf`（新的 `R0` 消费者，`PIPE_V`）** |
| `:4049` | `Muls(Lane[sCfS], Lane[sCfS], -1.0f, 1u)`（`cfS`） |
| `:4050` | `Gather(Lane[sBC], Lane[sTauS], LaneU[sZT], 0u, np)` |
| `:4051` | `Mul(Sm[T3], Sm[P0], Lane[sBC], np)` |
| `:4052` | `Gather(Lane[sBC], Lane[sCfS], LaneU[sZT], 0u, np)` |
| `:4053` | `Mul(Lane[sY], Sm[tA + k*pad], Lane[sBC], np)` |
| `:4054` | `Add(Sm[T3], Sm[T3], Lane[sY], np)` |
| `:4057-4060` | 两句 `M1DRowUpd`（= 基线 `:4031/:4033`） |
| `:4062-4064` | 三句 `GetValue`（= 基线 `:4036-4038`，仍未手写同步） |

### 9.6 本地替身与证据文件

| 路径 | 用途 |
|---|---|
| `ref\research\divsqrt_probe\shim\kernel_operator.h` | 本机替身。`:309/:310` 裸 `GetValue/SetValue`；`:336-347` 带 OOB 检查的版本；`:354-355 HsRaw`；`:371 HsUbRegister`；`:423 UbLimitBytes()=196608`；`:500-516` **`PipeBarrier` 是 `{}`、`SetFlag/WaitFlag` 只加计数 ⇒ 语义空操作**；`:542 Duplicate`；`:564-569 Axpy`；`:579-586 MulAddDst`（注释 `:576-578` 自认真机可能融合 FMA） |
| `ref\research\divsqrt_probe\mk_phaseA.py` | 13 个改动点的权威清单（`A-1..A-6`、`S-1`、`A-7..A-13`，其中 `A-9..A-13` 是**一个**替换） |
| `ref\research\divsqrt_probe\mk_pA_safe.py` | `MulAddDst → Mul+Add` 的去 FMA 化脚本 |
| `ref\research\divsqrt_probe\dvlib.py` | 建/跑/判库；`build()` 用 `g++ -O2 -std=c++17 -w -pthread -DHS_EXPECT_ALINE=1`，include 顺序 `poison → shim → hostsim_kmax2 → vardir` |
| `ref\research\divsqrt_probe\logs\pA_result.json` | 80 格原始数据（含 `:3905`/`:3923` 执行计数） |
| `ref\research\W571y_SYNC_VEC_IMPL.md` | 构造说明书。`§1.1` 逐站点序列；`§1.3` 可拆性表（SYNC-1 不可单删、SYNC-2 由 `lead→tensor` 逼出、**SYNC-3 可删**）；`§2.8` `cf` 逐位等价证明；`§2.9` 未落地的整段回读设计；`§5.1` 阶段A 计数 `32/34/107/135` |
| `ref\research\W571y_DIV_SQRT_BITEXACT.md` | `§5.2` 实测 `V_S/S_V/pairs` 表（基线 `15:56/34/45`、`16:60/36/48`、`50:200/110/155`、`64:256/138/197`）；`[实测]` `:3905` 计数 `REALCOUNT … 13+14+48+62 = 137`；`[实测]` `var_pA_safe` 16 格全 `Vbit/Wbit` EQ |
| `ref\research\W571y_FLAG_PRICE_LIT.md` | `:16` / `:272-273` / `:279` 关于「`GetValue` 走 `PIPE_S`、编译器自动插 `V_S`」的官方来源整理 |
| `ref\research\W571_N256_MASTER_SYNTHESIS.md` | `§7.88.3` 后扫零排空范式；`§7.89.4②`「`V_S` 消不掉，只能消 `GetValue`」（**与本文 §2.1 一致，且与「手调同步位置无效」自洽**）；`§7.93.4` 三条护栏；`§7.93.7` 12 条未证实项 |
