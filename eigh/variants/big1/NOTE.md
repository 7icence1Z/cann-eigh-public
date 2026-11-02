# big1 —— 占位，不可提交

**状态**：kernel 与基线 `w517\impl_kind2` 逐字节相同（385 990 B，
md5 `2378ef6f0eb88bcce47636adcd50bde1`）⇒ 这个变体**不能提交**，分数与基线相同。

**已就位（仅为下一步预埋，尚无 kernel 路径）**：

| 位置 | 内容 |
|---|---|
| `op_kernel\linalg_eigh_tiling.h` | `EIGH_GEMM_BACKEND 0`、`EIGH_WS_BIG_PAD_BYTES`、`EIGH_WS_BIG_SLOT_BYTES = 2 MB`、`bigIters/bigPasses/bigPanel=32/reserve1/cubeTiling` |
| `op_host\linalg_eigh.cpp` | `kind = (n>=129 && n<=216) ? 1 : 0`；cube tiling `usedCoreNum=1; singleCoreM=128; singleCoreN=n; singleCoreK=n` |

**占位期的三个编译期笔误（w521 首次真正编译时抓到，全部已修）**：

1. `static_assert(EighGmSliceFloats(216) * 4 < EIGH_WS_BIG_SLOT_BYTES, "big slot must hold one slice")`
   —— 拿**老路径**的 slice（2.45 MB）去比新路径的 slot，恒假 ⇒ 已删除。
2. `EighBigSliceFloats(n)` 原来写成宏，**括号不平衡**（多一个 `)`）⇒ 任何编译都过不去；
   已改成 `constexpr inline int64_t EighBigSliceFloats(int64_t n)`（host 与 kernel 都是 C++）。
   顺带把 slot 从 1 MB 提到 **2 MB**：`EighBigSliceFloats(256)*4 = 1 574 912 B`，1 MB 装不下。
3. `TCubeTiling` 少了命名空间（真机与 hostsim 的同名学生体都在 `AscendC::tiling` 里）⇒
   字段改成 `AscendC::tiling::TCubeTiling`，本地 stub 也挪进同一命名空间。

⇒ 修复后 `hostsim_chk\run.py --variant variants\big1 --n 15` **PASS**（kernel 仍与基线逐字节相同）。
**这些笔误说明"占位但没编译过"的目录不能算"已就位"**——记录在此，避免再被当成已验证的基础。

⚠ **已知会挂**：`n=129..216` 被 host 路由到 `kind=1`（MIX 核），但 kernel 里没有对应实现，
现在提交这一段会直接跑空。M1 落地时必须先补 kernel 路径，或在补完前把 host 的 kind 判断改回 0。

---

# ⚠ 毒药警示（写在这里，因为这条差点让一个错的实现"变绿"）

> **"放宽区间搜索"是毒药。**
>
> 世俗方程归并时，若 `(d_i, d_{i+1})` 区间内找不到括号（`f(lo)`、`f(hi)` 同号），
> 把搜索区间往外扩，会**抓到相邻的根**。后果：`S2orth`（特征向量正交性）从 1e-10 变成 **1.0**，
> 而退化计数器 `fb` 是 **0**——**看起来更绿了**，判据甚至"通过"。
>
> 正确做法：区间必须严格 `(d_i, d_{i+1})`；越界就是 deflation 失败，**计数并走失败路径**，
> 绝不扩区间、绝不 clamp、绝不 nudge。这条已在 C10(e) 里固定为契约的一部分。

同类毒药（都实测过，别重犯）：

- 强行令 `v_i = 1` 再解世俗方程（近极点处错到 1e-2）；
- 用 A22 的 rank-2k 代替矩形尾部（S1 停在 1.7–3.2 却不报错）；
- 抄 DLAHR2 的"单位元在 k 行"约定（C2 是 **k+1 行**）；
- 混用 `T` 与 `Tᵀ`；
- 相信 `fb` 归约计数多于相信判据。

---

# 代数契约的验证程度（措辞限定）

> **C1–C11 代数契约在 float64 下已证**（S1 绝对残差 `7.8e-16…1.1e-14`），
> 并且在 float32 下亦成立（S1 绝对残差 `4.2e-7…9.5e-6` ≈ `(1–26)·eps₃₂·max|A|`；
> 而四条 `[FIX]` 抄错的签名是**相对误差 O(1)**、`1.7–3.2` 量级，两者差 5–6 个数量级）。
>
> **不得**表述为"算法已证"或"算法已在 f32 下证毕"：M1 的 C++ 落地（DD 分解、cube 拼接、
> 跨核同步）尚未实现，S1–S5 证明的是**代数契约**，不是实现。

单精度下唯一**不可用**的地方是世俗方程（`f(λ)=1+ρΣzⱼ²/(dⱼ−λ)` 在近极点处单项 ~1e7、
互相抵消到 O(1)，f32 分辨率不足）——世俗方程必须在 f64/DD 中求解。这一点在设备上就是
`d`、`z` 反量化到 f64（或 DD 对）后求解、根回写 f32，不是"额外加的精度"。

**内部门槛 0.4 的适用范围（按 parent 裁决写清）**：

- 门槛 `S4 ≤ 0.4` 只对**判题真实 12 例**生效：f32 + 世俗 f64 的最坏是 **0.2148**
  （`cell_200_2_0` batch 1，54% 预算），**通过**；DD sytrd 版最坏 0.1464。
- 合成族（uniform/wigner/clustered）里 f32+世俗f64 会到 **0.4401**（n=129 uniform），
  **超限如实记录**：那是**非判题族**，不是判题用例；也正因为如此，
  `EIGH_BIG_DD_SYTRD` 开关必须同时建好（真机若 WA，下一发只翻开关，0.1464，+100 µs）。
- 真机已被证明通过的消耗是 **0.86**（wigner 族 12/12 Pass）⇒ 0.2148 对它是 **4 倍余量**。

---

# 记账约定

- 每个变体 `NOTE.md` + `RESULT.md`；`RESULT.md` 记四道闸门（`lint_device.py` = 0 ERROR →
  `ws_check.py` → `hostsim_chk\run.py --suite` = 12/12 PASS + HSYNC hazard=0 + WSYNC 无 OOB →
  每元素预算 ≤0.4）。
- **两个 hostsim 进程绝不能同时跑。**
- 上一份原始数据：`work\w521\final_table_v2.txt`（f64，36 例，`fb=0`）；
  f32 + 真实 12 例见 `work\w521\F32_REPORT.md`。


---

# 【W523-big1 接线（本次会话，2026-10-31）】

## 0. 一行结论

**本包在 2026-10-31 未提交。** 主控按设备实测每矩阵成本折算过：整条大 n 新路径整包净收益只有
**+0.04 分**，不值得消耗一次提交机会；而且 §5 的数值诊断显示新路径**能跑通、确实走新路径，但精度不合格**
（λ 相对误差 2.6%、V 不是 A 的特征基），所以它本来也不该提交。
本文件其余部分是"接线做到什么程度"的如实台账，供接手的人直接用。

## 1. 本次会话改了什么（只碰了 3 个文件，全在本目录内）

| 文件 | 改动 | 目的 |
|---|---|---|
| `op_kernel\eigh_big_wire.h` | **新增**（17788 B） | 接线层：`FillSymFromTriangle`（GM 侧三角填充）+ `RunBigSlices`（逐 slice 串起 sytrd → D&C → 回代，并把 λ 写进用户 `w`）+ `RunBigPath`（AIC/AIV 角色划分）。**不分配任何 UB**（本路径 UB 只剩 512 B 余量）。 |
| `op_kernel\linalg_eigh.cpp` | +1 行 include（L17）、+8 行分发（L7963-7966） | 新路径门限命中时直接 `RunBigPath` 并 `return`，位置**在 `if ASCEND_IS_AIC { return; }` 之前**。小 n 恒不进这里 ⇒ 老路径逐字节不变。 |
| `op_kernel\linalg_eigh_tiling.h` | 重写大路径偏移镜像 + 加 `static_assert` | `EighBigOff*` 必须与 `eigh_big.h` 的 `BigLayout::Init` **逐字段一致**（见 §6 的 offTau 事故）。 |
| `op_host\linalg_eigh.cpp` | **未改**（见 §7 第 2 条） | 原计划在这里显式设 `bigMode` 与 `cubeTiling`，按主控"冻结源码"要求没动。 |

`eigh_big.h` **我一行都没改**（另一个 agent 的所有权）；本次会话里它又被所有者改过一次（见 §2 时间戳/哈希）。

## 2. 权威来源 + sha256 台账（每次集成都整份从权威目录重拷，禁止在包内改别人的拷贝）

| 文件 | 字节 | sha256 | md5(前16) | mtime | 权威来源 / 归属 |
|---|---|---|---|---|---|
| `eigh_big.h` | 38137 | `af64d7fd8cd3451806cac70ec8294ac94ca6eb3f7f7e09b1a7fb86b7a08a0c4d` | `38e9ae91bdc84cc3` | 10-31 19:50:14 | 所有者 |
| `eigh_big_sec.h` | 75964 | `d6fd5c7daacbfba5787a107ff79a498c7f974d03e85841a88e9b2c439c1394ea` | `06eabf2e54a28182` | 10-31 19:43:15 | 所有者 |
| `eigh_big_dc.h` | 42963 | `7b2f1a8bf60655c8624207643056e04648c4575b07e8273909fc25dc09e6b5ac` | `9249055384fc9f10` | 10-31 19:29:18 | 所有者 |
| `eigh_big_backtr.h` | 26256 | `168d8ef26340c35967f441b146e5bf687b0c1b3e2999c259bade3eb8c4467241` | `d00da22d8c3b53c3` | 10-31 19:29:18 | 所有者 |
| `eigh_big_wire.h` | 17788 | `2dc395380a8754e9f5ade29c07704d4b4ae9af737678b0738dc481b6ec2258dd` | `bd813f6aa3273638` | 10-31 20:22:21 | **我的** |
| `linalg_eigh_tiling.h` | 13549 | `a8e1fa26bc1dd4fa8308cb6a2ac259ac09c4819b97dcbe99cec4e19bed1a1f22` | `424fc470c7a97fe9` | 10-31 19:52:48 | **我的** |
| `linalg_eigh.cpp` | 386988 | `04598773b22f69975748ba636c6242de981ac64af64dcd864d302b3251241108` | `b2894ce5680794e5` | 10-31 19:34:14 | **我的**（主体是基线） |
| `op_host\linalg_eigh.cpp` | 7989 | `0d38bfb65e2616d7dddd86db44a52ac919b6b62d21569e38edca8a88f22968ba` | `4d8963aba0c4a301` | 10-31 15:53:11 | **我的**（本次会话**未改**） |

`eigh_big_sec.h` / `eigh_big_dc.h` / `eigh_big_backtr.h` 三个都是**本次会话从所有者目录整份重拷**进来的，
拷完没有再动；包内**没有**任何 P-1/P-2/kBS 之类的本地私改补丁（历史补丁已全部丢弃）。
`eigh_big.h` 的所有者在我拷完之后**又改过一次**（19:50，38 137 B，sha256 前缀 `AF64D7FD8CD3451806CAC70E`）——
主控消息里引的 `38E9AE91BDC84CC3E40E1636322308EA` 是更早的版本，**以磁盘现值为准**。

## 3. 编译状态（本地能给出的最强证据；本机没有 CANN 编译器）

**3.1 hostsim 端到端真的编译 + 真的跑**（不是"看起来能编"）：
`g++ -O2 -std=c++17 -pthread -I work\w514\hostsim_chk -I <本包 op_kernel>` 一次通过、0 error，
跑出来不是空转（§5 有 UB/WSYNC 计数与数值）。

**3.2 设备分支语法 lint（用编译器的预处理器，比文本扫描器可信）**：
`g++ -fsyntax-only -std=c++17 -nostdinc++ -D__DAV_C220_VEC__ -I<空 kernel_tiling stub> -I work\w522\c -I<模块目录>`
再配一个真的实例化这些模板的 TU，四个模块**全部 rc=0**：

| 文件 | 设备 lint | 实例化了什么 |
|---|---|---|
| `eigh_big.h` | rc=0 | `SytrdBuffers` / `SytrdBlocked` / `BigLayout` |
| `eigh_big_sec.h` | rc=0 | `SecApplyColumnSigns` 等 |
| `eigh_big_dc.h` | rc=0（需 `-DEIGH_DC_SEC_FILE=eigh_big_sec.h`） | Cuppen 主流程 |
| `eigh_big_backtr.h` | rc=0 | 7 参 `EighBackTransform` + `EighBackTransformTp<false>` |

**3.3 `work\w514\lint_device.py --kernel <本包 op_kernel> --also-hdr`：24 ERROR / 64 WARN，全部不在我的文件里。**
`linalg_eigh.cpp`、`eigh_big_wire.h`、`eigh_big.h`、`linalg_eigh_tiling.h` 都是 **0 ERROR / 0 WARN**；
逐文件：`eigh_big_dc.h` 19 ERROR + 6 WARN、`eigh_big_sec.h` 2 ERROR + 58 WARN、`eigh_big_backtr.h` 3 ERROR。

**3.4 `8bc2be1b`（报 dc 19 ERROR / sec 2 / backtr 3）与 `bb8939b4`（rc=0）"矛盾"的全部真相：
两个数字都对，量的是两个不同的东西。**

* `8bc2be1b` 用的是 `lint_device.py` 这类**正则文本扫描器**，不看 `#if`，扫到什么算什么；
* `bb8939b4`（以及我在 3.2 复跑的那一遍）用的是**真编译器**，被 `#if` 关掉的代码根本不存在。

那 24 个 ERROR 逐条落在**设备侧被裁掉的预处理分支**里（我把守卫栈一条条打印出来核对过）：

| 文件:行 | 内容 | 所在守卫 | 设备侧编译吗 |
|---|---|---|---|
| `eigh_big_dc.h:200` | `::sqrtf(x)` | `#if defined(EIGH_DC_HOST)` | 否 |
| `eigh_big_dc.h:614/616/638/640/642/644/746`（共 18 处） | `::printf` 调试转储 | `#if EIGH_DC_DEBUG` | 否（默认关） |
| `eigh_big_sec.h:69` | `#include <cmath>` | `#if !(defined(__DAV_C220_VEC__) \|\| defined(__CCE_KT_TEST__))` | 否（`-D__DAV_C220_VEC__`） |
| `eigh_big_sec.h:764` | `printf` 括号调试 | `#ifdef EIGHSEC_DBG_BRACKET` | 否 |
| `eigh_big_backtr.h:65` | `#include <cmath>` | `#if !defined(__DAV_C220_VEC__) && !defined(__CCE_AICORE__)` | 否 |
| `eigh_big_backtr.h:88` | `std::printf`（`EIGH_BT_CHECK` 内） | `#if EIGH_BT_ASSERT`（只有 `EIGH_BT_HOST` 时才为 1） | 否 |

⇒ 这 24 个 ERROR 是**扫描器假信号**，不是设备阻断项。真正的闸是"编译器 + 正确宏 + 空 tiling stub"，它给 rc=0。
`linalg_eigh_tiling.h:4` 那句 `#include <cstdint>` 同理：**12/12 已上云的基线
`work\w517\impl_kind2\op_kernel\linalg_eigh_tiling.h:4` 一字不差也这么写**，设备侧实测可编。

**3.5 本机做不到的事（不许含糊）**：本机没有 CANN 编译器 ⇒ 我**没有**做过真机编译、也没有真机运行。
上面所有"编译通过"都限定为 **hostsim 编译 + 设备分支的 g++ 语法 lint**。

## 4. n=200 "12 分钟不返回" 的定性（一行结论）

**不是模块死循环，也不是 hostsim 慢，是我镜像的偏移公式写错 → `EIGH_CHECK` 断言失败 → 无限自旋。**
`eigh_big.h` 的 `EIGH_CHECK` 在没定义 `EIGH_BIG_HOSTSIM` 时走 `for (volatile int;;++_spin){}`：
**不打印任何东西、不退出**。失败点是 `lay.offTau`（我的 `EighBigOffTau` 多算了一组 `P*kBS²`，
与 `BigLayout::Init` 的 `offTp + P*kBS² + 2n` 不一致）。按 `Init` 逐字段重写偏移镜像并加 `static_assert` 之后：
n=136/batch=1 端到端 **0.95 s** 返回、`guard_hits=0`；n=200/256 同量级（§5）。
另注：`work\w514\hostsim_chk` **不提供** `AscendC::EighHostFail`，所以在这套 harness 里**不能**
用 `-DEIGH_BIG_HOSTSIM` 走"报错退出"那条路（会变成 `'EighHostFail' is not a member of 'AscendC'`）。
这个坑写在 `eigh_big_wire.h` 的头注释里，别再踩。

## 5. 跑通情况与数值（hostsim，blocks=1，mode=0 随机对称，seed=7）

| n | batch | uplo | 墙钟 | UB 占用 | workspace | guard_hits | setflag/waitflag | 残差 ‖AV-VΛ‖/‖A‖ | 正交性 ‖VᵀV-I‖ | pr_W | λ 相对误差 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 136 | 1 | 0 | 0.95 s | 47 584 B | 976 896 B | 0 | 0/0 | 1.50e+00 | 9.6e-06 | 0.147 | — |
| 200 | 1 | 0 | 1.23 s | 65 760 B | 4 981 760 floats | 0 | 0/0 | 1.35e+00 | 1.3e-05 | 0.190 | 2.6% |
| 200 | 1 | 1 | 1.24 s | 65 760 B | 同上 | 0 | 0/0 | 1.35e+00 | 1.3e-05 | 0.190 | 2.6% |
| 256 | 1 | 0 | 1.95 s | 81 664 B | 5 315 072 floats | 0 | 0/0 | 1.46e+00 | 1.6e-05 | 0.289 | — |

* 墙钟是 **PC hostsim** 的数，与真机 µs 无换算关系，只能看量级和"不挂"。
* `setflag=0 waitflag=0 unmatchedWait=0` 与 `flags.py` 审计口径一致（§7 第 1 条：本层**不用**任何跨核原语）。
* **数值不合格**：‖AV-VΛ‖/‖A‖ ≈ 1.35（随机量级），`diag(VᵀAV)` 与 λ 差 16.8、非对角最大 6.9
  ⇒ **V 是一个"正交但不是 A 的特征基"的矩阵**（正交性 1e-5 说明各步 Householder 反射确实执行了），
  同时 λ 相对误差 **2.6%**（升序对，说明 λ 是另一条有序但偏移的谱）。
  这个组合最像"sytrd 出来的是另一个算子的三对角"或"D&C/回代的列/行约定错位"。
  本层已逐项排除自己的嫌疑：A 填充落在 `lay.offA`、`BindAll` 绑的也是 `lay.offA`、λ 与 D&C 的 d 同址、
  workspace 无踩踏（guard_hits=0）、UB 无越界。**属模块内在或模块间约定问题**，已如实报主控，
  在定位之前**不要提交**。

## 6. 我自己犯的、已修掉的两个错（留档防重犯）

1. **`EighBigOffTau` 多算一组 `P*kBS²`** ⇒ `EIGH_CHECK` 无限自旋（§4 的"12 分钟"就是它）。
   修法：`EighBigOff*` 全部照 `eigh_big.h::BigLayout::Init` 逐字段抄，并加
   `static_assert(EighBigOffVpan(129) + EIGH_BIG_BS*129 == EighBigSytrdFloats(129))` 这类自检。
2. **λ 的搬运必须在回代之后、且 `PipeBarrier<PIPE_ALL>()` 之后**：`EighTridiagEig` 把 λ 覆盖写回
   `bf.d`（= `arena + lay.offD`），回代只碰 `V/tau/Tp/QG/ws`，两者不重叠；但我一开始在 D&C 之前就把
   `d` 的指针取走了（"指针早取"陷阱）。

## 7. 未完成 / 风险（接着做的人先看这段）

1. **AIC/AIV 角色划分（最大未验证项）**：本层**故意不用任何跨核原语**（无 `CrossCoreSetFlag`、
   更无 `SyncAll`），`RunBigPath` 就是 `if ASCEND_IS_AIC { return; }` + AIV 全干 ——
   **与 12/12 上云基线 `w517\impl_kind2` 的 AIC 分支逐字同形**（核对过：基线里一个 flag 都没有）。
   于是**所有 GEMM 都由 AIV 侧发起 cube 的 `MatmulImpl`**。**真机是否允许 AIV 发起 cube，本机无法验证**；
   若不允许，需要 `EighGemm` 内部逐次握手（所有者的事），本层届时只需把 AIC 那句换成同一句
   `RunBigSlices(...)`（2 行）。
2. **`op_host\linalg_eigh.cpp` 还没写大路径门限**：`bigMode`（= tiling 结构里的 `reserve1`）目前靠
   host 侧 tiling 结构零初始化才等于 0（= 走新路径），**不是显式设的**；`cubeTiling` 也没填
   （hostsim 里我用 `singleCoreM/N/K = n` 的兜底 `TCubeTiling` 顶上，设备侧必须由 host 填）。
   需要 3 行：`n>=129 && n<=256 && n%8==0` 时 `bigMode = 1`。按主控"冻结源码"要求本次没动。
3. **uplo 语义三个待确认项**（主控点名要答）：
   - (a) 填充是**就地**写在同一个 GM 缓冲区、下游读的就是它：**是**。目标是 workspace 里的
     `arena + lay.offA`（`BigLayout` 给 sytrd 的输入矩阵位），`SytrdBuffers::BindAll` 绑的也是 `lay.offA`，
     写完立刻 `PipeBarrier<PIPE_ALL>()`；**用户输入的 `A` 只读不写**（与老路径不同：老路径就地镜像 `A` 自身）。
   - (b) batch>1 时**每个 slice 都填**：是。循环里 `arena = wsUser + (b % blkNum)*sliceFloats`、
     `gSrc.SetGlobalBuffer(Aall + b*n*n, n*n)` 都按 `b` 重新绑定；但 **batch=4 的端到端用例这次没跑**
     （本地只跑到 batch=1），属"代码上成立、未实测"。
   - (c) `uplo==1` 读 `src[j*n+i] (i>=j)`（上三角）——与老路径 `linalg_eigh.cpp:7944-7952` 的镜像规则逐字一致，
     但按要求**还没做"塞 ±1e30 垃圾数据看读哪半边"的实测**（`work\w522\d\uplo_gen.py` + `uplo_probe.py`
     只读运行即可）。**这条必须补测后才能谈 correctness。**
4. **`lint_device.py` 的假信号建议直接修工具**：给它加一条"落在宿主专用 `#if` 分支里的行不报 ERROR"的规则，
   比每次人工解释省事。该文件不在我辖区，我没改。

## 8. 小 n 回归（老路径未受影响，实测而非"逻辑上不可能"）

同一份编译产物（当前源码：`eigh_big_wire.h` + 改过的 `linalg_eigh.cpp`/`linalg_eigh_tiling.h`），
hostsim 跑 n=15/16/50/64，UB 与 workspace 占用**与本次改动前完全一致**，数值全部合格：

| n | UB 占用 | workspace | 残差 | 正交性 | pr_W | max\|Δλ\|
|---|---|---|---|---|---|---|---|
| 15 | 7 388 B | 15 360 B | 6.6e-07 | 3.3e-06 | **1.0000** | 1.6e-06 |
| 16 | 7 680 B | 16 896 B | 6.3e-07 | 2.5e-06 | **1.0000** | 1.6e-06 |
| 50 | 53 856 B | 137 216 B | 1.0e-06 | 7.5e-06 | **1.0000** | 6.7e-06 |
| 64 | 71 776 B | 255 488 B | 1.2e-06 | 9.2e-06 | **1.0000** | 3.7e-06 |

含义：**门限（`n>=129 && n%8==0`）之外的行为一字未变**；同一 harness 下小 n 正确、大 n 错，
说明问题在**新路径自身（模块或模块间约定）**，不在 harness、不在分发、不在环境。
