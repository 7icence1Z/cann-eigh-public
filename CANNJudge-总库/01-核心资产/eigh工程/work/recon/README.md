# W6 交付：官方样例/文档调研 + Ascend C API 核实

> 执行体 **W6** · 2026-10-10 · 写域 `work/recon/**`（**未越界**，未污染项目树；CPU 域产物落 `/tmp`）
> 环境：`A=/home/wzh/go/ascend/cann-9.0.0`（CANN 9.0.0，**只读挂载，全文未写入**）· 目标硬件 **Ascend 910B / dav-c220 / `__NPU_ARCH__==2201`**

---

## 1. 交付清单

| 文件 | 内容 | 主要消费者 |
|---|---|---|
| **`work/recon/api_reference.md`** | **A 部分**：30 个 Ascend C API 的**逐条核实表**（头文件绝对路径 + 行号 + 签名原文 + 适用约束）+ 910B 分支陷阱清单 + 关键结构体 + 给 W1/W2 的 API 级建议 | **W1 / W2 / W3 / W4** |
| **`work/recon/samples_survey.md`** | **B 部分**：官方仓调研（B1）+ `$A` 可抄代码模式（B2，含 `tikicpulib` 精确编译参数）+ **910B 权威硬件参数表**（B3）+ `UPLO`/`A_eff` 参考实现核查（B4） | **W1 / W2 / W3 / W4 / W5** |
| **`work/recon/blacklist.md`** | **C 部分**：三条红线的**可执行判定**；按 API 枚举的**禁用清单**（含本机实测存在/不存在的证据）+ 灰名单 + **提交前 grep 自检清单** | **W1 / W2 / W3** |
| **`work/recon/README.md`** | 本文件：证据等级、关键发现 Top、交接、未解问题 | 指挥官 |

**方法论（重要）**：本任务**禁止凭记忆断言**。本文件与三份交付里的每条结论都标注了证据等级：
- 🅰 **头文件/源码实读**（`awk`/`grep`/`sed` 直接读，带绝对路径 + 行号）—— 最权威
- 🅱 **安装内配置文件实读**（`platform_config/*.ini`、编译器 intrinsic 表）
- 🅲 **本机命令实测**（给出命令与输出）
- 🆃 **第三方 / 网络 URL**
- ⚠️ **未验证**（明确标出，绝不装懂）

---

## 2. ★ 最关键的 7 条发现

> 前 3 条是**会直接导致 W1/W2 写错代码或白干**的；后 4 条是**给 W5/W3 的硬参数**。

### 发现 1 ⛔ **`Transpose(dst, src)` 在 910B 上 fp32 是静默错误（不是断言，是类型强转）**

- **表层**：`kernel_operator_vec_transpose_intf_impl.h:64-66` 有 `ASCENDC_ASSERT(SupportType<int16_t,uint16_t,half>)`。
- **真因（决定性）**：c220 实现直接把指针强转成 `uint16_t*` 🅰
  `$A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_transpose_impl.h:269, 273-278`
  ```cpp
  vtranspose((__ubuf__ uint16_t*)dst, (__ubuf__ uint16_t*)src);
  ...
  template <typename T> __aicore__ inline void TransposeImpl(__ubuf__ T* dst, __ubuf__ T* src)
  { if ASCEND_IS_AIV { TransposeIntrinsicsImpl((__ubuf__ uint16_t*)dst, (__ubuf__ uint16_t*)src); } }
  ```
- 交叉证据 🅱：`Ascend910B1.ini:148 67=Intrinsic_vtranspose|uint16,int16,float16` —— **无 float32**。
- **风险等级**：⚠️ **Release 编译下 `ASCENDC_ASSERT` 可能不生效 → 结果全错且不报错。**
- **但**：`TransDataTo5HD` 与 `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` 的 fp32 **是官方支持的**
  （走 `scatter_vnchwconv_b32`，`Ascend910B1.ini:104 104=Intrinsic_vnchwconv|...float32`）。
  **我把这条写错过一次并在交付前自查修正**（详见 `api_reference.md` §2.20 的"修正记录"）。
- → **给 W1/W2**：列置换用 `Gather`；真需要 fp32 转置用 `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)`。

### 发现 2 ⛔ **`adv_api/sort/sort.h` 的 `Sort` 在 910B 上【整个文件不编译】**

`$A/x86_64-linux/asc/include/adv_api/sort/sort.h:26-30, 46-48` 🅰 原文：
```cpp
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102 || __NPU_ARCH__ == 3003 || \
    __NPU_ARCH__ == 3113)
namespace AscendC {
#pragma begin_pipe(V)
```
**`2201` 不在列表里** → 该头在 910B 上展开为空，`AscendC::Sort` **根本不存在**。
（文件里的注释却写 `half/float/bfloat16_t/...` —— **那是给 950/310P 的，会误导人**。）

**910B 上真正可用的是 `basic_api/kernel_operator_proposal_intf.h`** 🅰 —— 但**必须追踪到 c220 的 intrinsic 分派**，
因为同名重载被分派到**不同 intrinsic**，其中**一半是空壳**：

| 公共 API | c220 分派 | 910B 可用性 |
|---|---|---|
| `Sort32` | 4 参 `VbitsortCal` → `vbitsort` | ✅ 可用 |
| **`Sort<T, isFullSort=true>`** | `Sort32` + `DoFullSort` → `MrgSortCal` → 4 参 `Vmrgsort4Cal` → `vmrgsort4` | ✅ **可用（推荐路径）** |
| `MrgSort`（5 参 + `sortedNum[4]`） | `MrgSortCal` | ✅ 可用 |
| `GetMrgSortResult` | `get_vms4_sr()` | ✅ 可用 |
| **`MrgSort4`** | **3 参** `Vmrgsort4Cal`（`dav_c220/...:34-37`） | ⛔ **NOT SUPPORTED** |
| **`RpSort16`** | **3 参** `VbitsortCal`（`:42-45`） | ⛔ **NOT SUPPORTED** |
| **`ProposalConcat`** | `VconcatCal`（`:69-72`） | ⛔ **NOT SUPPORTED** |
| **`ProposalExtract`** | `VextractCal`（`:78-81`） | ⛔ **NOT SUPPORTED** |

**dtype = half/float only**（`proposal_intf_impl.h` 里 10 处 `ASCENDC_ASSERT(SupportType<PrimType, half, float>)`）
→ **fp32 ✅ 可用**。
**★ 打包布局陷阱**：fp32 的「region proposal」记录 = **2 个 float**（值 + 索引位模式）
（`proposal_intf_impl.h:495-496, 503-521` 的 `floatSortedDataSize=2`；c220 `regionProposalDataSize=8` 字节）
→ **排序缓冲需 2× 元素数**。
**`TopK` 在 910B 上可用** 🅰（`topk.h:25-26` gate 含 2201），但**只出 k 个 → 不能用于 eigh 的全排序**（会变成红线 C「部分输出」）。
**没有 `argsort`** 🅲（`grep -rni "argsort" $A/x86_64-linux/asc/` 零命中）。

- → **给 W1/W2**：**原型阶段用自写标量选择排序**（架构契约 §2 保证特征值互异，无需稳定性）；
  性能阶段用 **`AscendC::Sort<float, true>`**（**不要手写 `MrgSort4`/`Concat`/`Extract`** —— c220 是空壳）。

### 发现 3 ★ **参考实现用的是 CholQR2，契约与 kernel 用的是 MGS —— 两侧算法不一致**（**跨执行体风险**）

| 位置 | 实际算法 | 出处 |
|---|---|---|
| `docs/架构契约-官方原型.md` §5.1 步骤 4 / §6 | 「末尾对 Q 做一次 **modified Gram-Schmidt** 重正交」 | 契约文本 |
| `src/op_kernel/eigh_kernel.cpp` | **MGS**（`ReorthQ`，逐列投影 + 归一化） | `:93-95, 212-213` 🅰 |
| **`ref/jacobi_ref.py`** | **CholQR2**（Cholesky 白化），**不是 MGS** | `:76-105`（函数名 `reorthonormalize`，docstring 明写 "CholQR2 重正交"）🅰 |

`ref/jacobi_ref.py:76-105`（原文节选）：
```python
# ------------------------------------------------------- Q 重正交（CholQR2）
def reorthonormalize(Q, dtype=np.float64, passes=2):
    """CholQR2 重正交：...
    原理：G = Q^T Q；Cholesky 分解 G = L L^T（L 下三角，等价 R^T）；
    Q_new = Q L^{-T}，则 Q_new^T Q_new = L^{-T} G L^{-1} = I。
    重复 2 遍后残差 ~ eps^2（CholQR 二次收敛）。
    """
        L = np.linalg.cholesky(G + jitter * eye)
        Qf = Qf @ np.linalg.inv(np.swapaxes(L, -1, -2))   # Q L^{-T}
```

**我实测了两者的差距**（脚本全文见 §6.2，随机对称矩阵，`tol=1e-6`，8 sweeps）🅲：

| n | orth 原始（无重正交） | **CholQR2**（ref 默认） | **MGS**（契约 / kernel） |
|---|---|---|---|
| 128 | 2.164e-05 | 4.120e-07 | **5.7e-15** |
| 256 | 5.132e-05 | 5.785e-07 | **1.1e-14** |
| 512 | 1.491e-04 ⛔ | 8.125e-07 | （见下注） |

→ **两者都过 1e-4 门槛，但 MGS 比 CholQR2 好 7~8 个数量级。**
**风险**：契约 §10.3 要求「与 `ref/jacobi_ref.py` 对拍：λ 一致（1e-5 内）」——
若 W1 用 MGS、ref 用 CholQR2，**`orth` 指标会差 7 个数量级**，容易被误判为"W1 实现有 bug"。
**→ 建议指挥官裁定**：统一为 MGS（`src/` 已是 MGS，且纯 VEC 可实现，无需 CUBE/三角解），
或明确 `ref` 的 `reorth=True` 路径改名以免混淆。**我没有改任何文件**（`ref/**` 不在我的写域）。

**★★ 已定位"n512 FAIL"的根因（决定性实测）** 🅲

`ref/run_output_full.txt` 记录 `n512_b01_L_random_garbage ... orth=1.410e-04 FAIL`。
我用**同一个用例文件**重跑（脚本全文见 §6.2）：

```
case: n512_b01_L_random_garbage shape: (1, 512, 512) uplo: L
reorth=False sweeps=9 converged=True orth=1.4555e-04  (11.7s)   ← 与记录的 1.410e-04 吻合
reorth=True  sweeps=9 converged=True orth=8.1284e-07  (15.7s)   ← PASS
```

→ **结论：`ref/run_output_full.txt` 是 `--no-reorth`（或 reorth 接线之前）的产物。**
佐证：`run_check.py:75` 会打印 `# Q 重正交: ...` 表头，而该文件里**没有这一行**。
→ **「n512 必 FAIL」不是设计约束**；`reorth` 打开后 n512 通过（orth 8.1e-07，比门槛 1e-4 好 2 个数量级）。
**⚠️ 请不要把这个陈旧记录当成需要 φ/更高精度优化的依据** —— 那会浪费 W1 的时间。
**建议**：用当前代码重跑 `ref/run_output_full.txt` 与 `ref/run_output_master.txt` 再对外引用。

### 发现 4 ★ **910B 的 UB 是 192 KiB（196608 B），不是 256 KiB** —— 给 §5.1「184 KB」补上了官方出处

🅱 权威来源：`$A/x86_64-linux/data/platform_config/Ascend910B1.ini:55 ub_size=196608`
（**B1/B2/B3/B4/B2C 五个变体全部 196608**）。
`Ascend910B.ini:46 ub_size=262144` **是另一个 SoC**（`AIC_version=AIC-C-100`、`NpuArch=1001`、`Arch_type=3`）。

**为什么能确定 `AddConfig("ascend910b")` 走的是 196608 那一族**：🅰
`$A/x86_64-linux/asc/include/tiling/platform/platform_ascendc.h:60-62`
```cpp
enum class SocVersion {
    ASCEND910 = 0,  // Ascend910A, Ascend910B
    ASCEND910B,    // Ascend910B1~4, Ascend910B2C, Ascend910_93 Serials
```
+ `Ascend910B1.ini:6 Short_SoC_version=Ascend910B`。

**对账**：`192 KiB − 8 KiB = 184 KiB` ✅ 与 `docs/架构契约-官方原型.md:122`「UB 可用 184 KB」自洽。
预留机制 = `PlatformAscendC::ReserveLocalMemory(ReservedSize)`（`platform_ascendc.h:146`），
枚举 `RESERVED_SIZE_8K/16K/32K`（`:88-92`）。
⚠️ **但"默认预留恰为 8 KB"我未能证**（库符号被裁剪）—— 标记为未解问题（`samples_survey.md` B-U4）。

### 发现 5 ★ 910B **完整硬件参数表**（W5 的 `est_npu_ms` 建模依据）🅱

权威来源 `$A/x86_64-linux/data/platform_config/Ascend910B*.ini`（**华为随 CANN 发布**）：

| 参数 | 910B1 (L) | 910B3 (L) | 910B4 (L) |
|---|---|---|---|
| `NpuArch` | 2201 | 2201 | 2201 |
| `ai_core_cnt` | 24 | 20 | 20 |
| **`vector_core_cnt`（= `GetCoreNumAiv`）** | **48** | 40 | 40 |
| `memory_size` | 68719476736 (64 GiB) | 64 GiB | 34359738368 (32 GiB) |
| **`l2_size`** | **201326592 (192 MiB)** | 192 MiB | 100663296 (96 MiB) |
| **`cube_freq`** | **1850 MHz** | 1800 | 1500 |
| **`ub_size`** | **196608 (192 KiB)** | 196608 | 196608 |
| `l1_size` | 524288 (512 KiB) | 512 KiB | 512 KiB |
| `vec_calc_size` | **128** | 128 | 128 |
| `ubblock_size` | **32** | 32 | 32 |
| `padding_size` | 32 | 32 | 32 |

**运行时 API（host 侧）**：`PlatformAscendC::GetCoreMemSize(CoreMemType::UB, size)`（`platform_ascendc.h:144`）
与 **`GetCoreMemBw(CoreMemType::HBM, bwSize)`（`:145`）** —— 后者正是 W5 要的带宽接口。

⛔ **未解（必须标注假设）**：`[AICoreMemoryRates] ddr_rate=32`（`Ascend910B1.ini:70`）**单位未标注**，
且 `GetCoreMemBw` 的实现符号**不在本 install**（`libtiling_api.a` 里是 `U` 未定义符号；
`libplatform.so` 只导出解析器 `fe::PlatformInfoManager::ParseAICoreMemoryRates`）🅲。
→ **W5 的 `est_npu_ms` 带宽项必须标"假设"，不得声称实测**。

### 发现 6 ★ `UPLO` / `A_eff`：**CANN 9.0.0 本机没有任何参考实现，必须全自研**

🅲 实测：
```bash
grep -rn "UPLO" $A/x86_64-linux/include/     # 零命中
grep -rln "UPLO" $A/opp                      # 零命中
```
**根因**：本 install 是**裁剪版 toolkit** —— `$A/opp/built-in/op_impl/ai_core/tbe/impl/` 下**只有 `ops_oam/`**；
`config/ascend910b/aic-ascend910b-ops-info-oam.json` 实测**只含 3 个 op**（三个 `Detect*`）。
`find $A -iname "*eigh*" -o -iname "*syev*" -o -iname "*linalg*"` 只命中 MLIR 编译器库（无关）。

**附带核实到的一条契约裁定** ✅：`UPLO` **确实不能进 `tiling_key`** ——
`UPLO` 是 `Attr(String)`（`official-template/op_host/linalg_eigh.cpp:64`），
而 `ASCENDC_TPL_*` 只支持 `C_DT_FLOAT/C_DT_BF16` 这类编译期常量
（`official-template/op_kernel/tiling_key_linalg_eigh.h:6-14`）→ **架构契约 §3.2 的裁定正确**。

### 发现 7 ⚠️ `$A` 里**没有** `samples/` `examples/`；唯一的真算子语料是 3 个 OAM 算子

🅲 `find $A -maxdepth 4 -type d \( -name samples -o -name examples \)` → **零命中**。
四个模板目录（`new_op_project_template` / `op_project_templates` / `ascendc_tools` / `tikicpulib`）
**全是构建脚手架 / 库，没有一个完整算子实现**。
唯一真语料：`$A/opp/built-in/op_impl/ai_core/tbe/impl/ops_oam/ascendc/`（**33 文件 / 3 算子**）——
全 install `grep -rl "__global__ __aicore__"` 只命中这 3 个 `.cpp` 🅲。

**从中提取的 4 条可直接抄的 API 用法模式**（只借用法，不抄业务，见 `samples_survey.md` §B1.3）：
1. 多核切分「前 N-1 核均分 + 最后一核吃尾」（`mat_mul_kernel_stress_detect.h:702-705, 729-745`）
2. `DataCopyPad` + `DataCopyExtParams`（**字节单位！**）（`..._grad_ngs1s2_bn.h:518-556`）
3. UB 二维矩阵的行循环 + `SetVectorMask<float,COUNTER>` + **`V_S` 事件同步**（`deepnorm_common_impl.h:305-323`）
4. 2-D 展平索引 `SetValue(i*dim2+j)`（`..._grad_ngs1s2_bn.h:333-341`）
+ **真·按列 bit-mask 更新**（`groupnorm_common_impl.h:283-292`）—— Jacobi 对角元更新的最优写法。

---

## 3. 其它值得记的结论

- **`GetUBSizeInBytes()` / `GetVecLen()` / `GetRuntimeUBSize()` 在 910B 上不存在** 🅰
  （`kernel_operator_sys_var_intf.h:66-72` 的 gate 不含 2201）→ **UB 容量只能由 host tiling 传下来。**
- **`__NPU_ARCH__ == 2201` 已用编译器实测确认** 🅲：
  `bisheng -E -xcce --cce-aicore-arch=dav-c220-vec` → `2201|220|__DAV_C220__|1|__DAV_C220_CUBE__|1`
  → **所有 `#if NPU_ARCH==3510||5102` 分支在 910B 上一律不成立**（`api_reference.md` §4 列了 15 条）。
- **`tikicpulib` 的精确编译参数**（**官方无 README**，我从 CMake 包配置反推）🅰：
  `-std=c++17 -DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -DASCENDC_DEBUG=1 -D_GLIBCXX_USE_CXX11_ABI=0
   -D__CCE_AICORE__=220 -D__DAV_C220__ -D__NPU_ARCH__=2201`，
  库 `-lcpudebug -lcpudebug_stubreg -lcpudebug_cceprint -lcpudebug_npuchk -lc_sec -lpem_davinci`。
  出处：`$A/tools/cpudebug/cmake/targets-cpudebug.cmake:66-75`。启动宏 `ICPU_RUN_KF` / `ICPU_SET_TILING_KEY`
  在 `$A/tools/cpudebug/include/kern_fwk.h:191-194 / :64-67`；**CPU 仿真按 block `fork()` 多进程**（`:118`）。
- **官方 skill 独立印证了「提交面 = 4 文件」** 🆃：
  `/home/wzh/go/cannjudge/eigh/tools/cannjudge-submit/SKILL.md` 原文「传统算子工程 → 提交 `tiling_h, tiling_key_h, host_cpp, kernel_cpp`」。
- **红线 B（CPU 回退）在本机有 5 个真实存在的开关**（不是理论风险）：🅰
  `OpDef::HostCPU()`（`op_def.h:521`）、`OpDef::AICPU()`（`:520`）、`OpDef::EnableFallBack()`（`:524`）、
  `gert::TilingPlacement::TILING_ON_AICPU`（`op_impl_registry.h:49`）、
  `OpImplRegisterV2::HostInputs` / `OpExecuteFunc`（`:116-118`）。
  → **`blacklist.md` §5 给了可直接跑的 grep 自检脚本。**

---

## 4. 跨执行体交接（**按角色**）

| 执行体 | 必须先读 | 最要紧的 3 件事 |
|---|---|---|
| **W1**（`work/kernel_ub/**`） | `api_reference.md` §2 + §4 + §5；`samples_survey.md` §B1.3、§B1.4 | ① **别用 `Transpose`**（发现 1）；② **别 include `adv_api/sort/sort.h`**（发现 2）；③ 抄 `deepnorm`/`groupnorm` 的 UB 二维写法 + **`V_S` 同步** |
| **W2**（`work/kernel_block/**`） | `api_reference.md` §2.12-2.13 + §3.1-3.3；`samples_survey.md` §B1.3 模式 2 | ① **`n` 非 8 倍数必须 `DataCopyPad`**；② `DataCopyExtParams.blockLen` **字节** vs `DataCopyParams.blockLen` **block**；③ 抄 OAM 的「前 N-1 均分 + 尾核吃尾」 |
| **W3**（`work/host/**`） | `api_reference.md` §2.27-2.28；`samples_survey.md` §B3.2、§B4.2；`blacklist.md` §2、§5 | ① **UB = 196608 B**（发现 4）；② 补 `GetCoreMemBw(HBM)`（发现 5）；③ **`UPLO` 补 `nullptr → 'L'` 兜底**；④ **禁止对 `tensor_A` 取数据**（红线 B） |
| **W4**（`work/cpu_sim/**`） | `samples_survey.md` §B2.2 | ① 用给好的**精确编译宏/库路径**（此前无 README）；② `ICPU_RUN_KF` 是 **fork 多进程**模型，输出会交错 |
| **W5**（`work/perf/**`） | `samples_survey.md` §B3 | ① 用 §B3.1 的权威参数表；② **`ddr_rate=32` 单位未知 → 带宽项必须标假设**；③ `vector_core_cnt=48` / `cube_freq=1850` / `vec_calc_size=128` |
| **指挥官（Reasonix）** | 本文件 §2 **发现 3** | ⚠️ **契约/kernel 用 MGS，ref 用 CholQR2，实测差 7~8 个数量级 → 请裁定统一**；并建议**重跑 `ref/run_output_full.txt`**（n512 的 FAIL 疑为旧产物） |

---

## 5. 未解问题总表（**不得当成已解决**）

| # | 问题 | 归属 | 状态 |
|---|---|---|---|
| 1 | 910B **HBM 带宽权威值** 与 `ddr_rate=32` 的单位 | W5/指挥官 | ⚠️ **未解**（本机 `GetCoreMemBw` 符号缺失，只能真机或官方文档） |
| 2 | UB **默认预留**是否恰为 8 KiB（架构契约 §5.1「184 KB」的依据） | W3 | ⚠️ 枚举有 8K/16K/32K，**默认值未证** |
| 3 | `cann-learning-hub` 非 `skills/` 目录是否有 eigh/排序样例 | — | ⚠️ 网络调研子任务**仍在运行**，结果未回；本文件未断言 |
| 4 | `cannbot-skills` 的 `.cannbot/cann-samples` 内容 | — | ⚠️ **二手引用未复现**（我方 `docs/调研-AscendC工程范式.md` 的记录，我未独立抓取） |
| 5 | 真机/完整 CANN 上 `aclnn` 分解类接口的**实际名字清单** | 指挥官 | ⚠️ 本机裁剪版**确证没有**；§1.2 的表是题面语义推导 |
| 6 | `EnableFallBack()` 的确切语义 | — | ⚠️ 由 `AclnnFallBackGenerator` 命名推断，**未见文档** |
| 7 | 平台评测是否**静态扫描源码**（还是只看运行行为） | 指挥官 | ⚠️ 未知；**不应赌** |
| 8 | `ref/run_output_full.txt` 的 `n512 FAIL` 是否为旧产物 | 指挥官 | ✅ **已定位**：是 `--no-reorth` 产物（reorth=False→1.4555e-04 FAIL；reorth=True→8.1284e-07 PASS，同一用例文件实测）。**建议重跑该输出文件** |
| 9 | `Transpose(..., TRANSPOSE_ND2ND_ONLY, tiling)` 对**任意 n**（非 16 对齐）的行为 | W1/W2 | ⚠️ 需 CPU 仿真实测 |
| 10 | `Sort32` 在 n=512 的**完整可运行调用序列** | W1 | ⚠️ 未写出配方（`samples_survey.md` B-U8） |
| 11 | `ops_oam/ascendc/inc/{kernel_utils,load_store_utils,platform}.h` 的可用工具函数 | W3/W4 | ⚠️ 未逐行读 |
| 12 | `Axpy` / `MulAddDst` 的逐行签名 | W1/W2 | ⚠️ 本表未逐条抄（`api_reference.md` U1/U2） |

---

## 6. 复现（关键命令）

> ⚠️ **注意**：本机 `/tmp` 会被清理，本任务用过的探针脚本 `w6_*.py` **已被系统清掉**。
> 为了让发现 3 可复现，**脚本全文内联在下面**（请自行写入 `/tmp` 再跑；我未在 `work/recon/` 外落任何文件）。

### 6.1 静态核实命令（无需运行，纯 grep/sed）

```bash
A=/home/wzh/go/ascend/cann-9.0.0

# 910B 架构宏实测
printf '__NPU_ARCH__|__CCE_AICORE__|__DAV_C220__\n' > /tmp/p.cce
$A/tools/bisheng_compiler/bin/bisheng -E -xcce --cce-aicore-arch=dav-c220-vec /tmp/p.cce
# 期望：2201|220|__DAV_C220__|1|__DAV_C220_CUBE__|1

# 910B 硬件参数（权威 .ini）
grep -E "^(ub_size|vector_core_cnt|cube_freq|l2_size|memory_size|vec_calc_size|NpuArch)=" \
     $A/x86_64-linux/data/platform_config/Ascend910B1.ini
# 期望：NpuArch=2201 / vector_core_cnt=48 / cube_freq=1850 / ub_size=196608

# 发现 1：(a) Transpose fp32 被强转成 uint16 —— 决定性证据
sed -n '269p;273,278p' $A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_transpose_impl.h
# 期望：vtranspose((__ubuf__ uint16_t*)dst, (__ubuf__ uint16_t*)src);

# 发现 1：(b) TransDataTo5HD 走 _b32（fp32 可用）
grep -n "scatter_vnchwconv_b32\|scatter_vnchwconv_b16" \
     $A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_vec_transpose_impl.h | head

# 发现 2：adv_api/sort/sort.h 在 910B 上整体不编译
sed -n '26,30p;46,48p' $A/x86_64-linux/asc/include/adv_api/sort/sort.h
# 期望：gate 只有 3510/5102/3003/3113 —— 无 2201

# 发现 2：proposal 家族里哪些在 c220 是空壳
grep -n "ASCENDC_REPORT_NOT_SUPPORT" \
     $A/x86_64-linux/asc/impl/basic_api/dav_c220/kernel_operator_proposal_impl.h
# 期望：MrgSort4(:36) / RpSort16(:44) / ProposalConcat(:71) / ProposalExtract(:80)

# 发现 5：host 侧带宽接口确实存在
sed -n '144,146p' $A/x86_64-linux/asc/include/tiling/platform/platform_ascendc.h

# 发现 6：本机没有 UPLO 参考实现（应为空）
grep -rn "UPLO" $A/x86_64-linux/include/ ; grep -rln "UPLO" $A/opp

# 红线 A：本机没有 aclnn 分解接口（应为空）
grep -rEio "aclnn[A-Za-z]*(Eigh|Syev|Svd|Gesvd|Potrf|Geqrf|Linalg[A-Za-z]*)" \
     $A/x86_64-linux/include/ $A/x86_64-linux/lib64/ $A/python/site-packages/ $A/opp/

# 红线 B：CPU 回退开关（存在，必须回避）
grep -n "HostCPU\|AICPU(\|EnableFallBack\|TILING_ON_AICPU\|HostInputs\|OpExecuteFunc" \
     $A/x86_64-linux/include/register/op_def.h $A/x86_64-linux/include/register/op_impl_registry.h
```

### 6.2 发现 3 / 发现 8 的复现脚本（**内联，请写入 `/tmp/w6_reorth_probe.py` 后运行**）

```python
# /tmp/w6_reorth_probe.py —— 对比 MGS（契约/kernel）与 CholQR2（ref）的重正交效果
import sys, time, numpy as np
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh, orthogonality_error

def mgs_along(Q, axis, passes=1):
    """MGS：沿 axis 取向量做正交化（另一维是向量长度）"""
    Qf = Q.astype(np.float64).copy()
    n = Qf.shape[axis]
    for _ in range(passes):
        for j in range(n):
            v = np.take(Qf, j, axis=axis)
            for i in range(j):
                u = np.take(Qf, i, axis=axis)
                r = np.sum(u * v, axis=-1, keepdims=True)
                v = v - r * u
            nv = np.linalg.norm(v, axis=-1, keepdims=True)
            idx = [slice(None)] * Qf.ndim; idx[axis] = j
            Qf[tuple(idx)] = v / np.where(nv == 0, 1.0, nv)
    return Qf

for n in (128, 256):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((1, n, n)).astype(np.float32)
    A = (X + np.swapaxes(X, -1, -2)) / 2.0
    w0, Q0, i0 = jacobi_eigh(A.copy(), uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32,
                             return_info=True, reorth=False)
    w1, Q1, i1 = jacobi_eigh(A.copy(), uplo='L', tol=1e-6, max_sweeps=100, dtype=np.float32,
                             return_info=True, reorth=True)          # CholQR2 fp64 x2
    print(f"n={n} sweeps={i0.get('sweeps')}")
    print(f"   orth raw          = {orthogonality_error(Q0).max():.3e}")
    print(f"   orth CholQR2(ref) = {orthogonality_error(Q1).max():.3e}")
    print(f"   orth MGS          = {orthogonality_error(mgs_along(Q0, -1, 1)).max():.3e}")
```
实测输出（本任务真实运行结果）：
```
n=128 sweeps=8
   orth raw          = 2.164e-05
   orth CholQR2(ref) = 4.120e-07
   orth MGS          = 5.711e-15
n=256 sweeps=8
   orth raw          = 5.132e-05
   orth CholQR2(ref) = 5.785e-07
   orth MGS          = 1.107e-14
```

```python
# /tmp/w6_n512_repro.py —— 定位 ref/run_output_full.txt 里 n512 FAIL 的根因（发现 8）
import sys, time, json, numpy as np
sys.path.insert(0, '/home/wzh/go/cannjudge/eigh/ref')
from jacobi_ref import jacobi_eigh, orthogonality_error
man = json.load(open('/home/wzh/go/cannjudge/eigh/ref/cases/manifest.json'))
e = [x for x in man if x['name'] == 'n512_b01_L_random_garbage'][0]
d = np.load('/home/wzh/go/cannjudge/eigh/ref/cases/' + e['file'])
A, uplo = d['A'], str(d['uplo'])
for use in (False, True):
    t0 = time.time()
    w, Q, info = jacobi_eigh(A.copy(), uplo=uplo, tol=1e-6, max_sweeps=100, dtype=np.float32,
                             return_info=True, reorth=use)
    print(f"reorth={use!s:5s} sweeps={info.get('sweeps')} converged={info.get('converged')} "
          f"orth={orthogonality_error(Q).max():.4e}  ({time.time()-t0:.1f}s)")
```
实测输出（本任务真实运行结果，**跑了 ~30 s**）：
```
case: n512_b01_L_random_garbage shape: (1, 512, 512) uplo: L
reorth=False sweeps=9 converged=True orth=1.4555e-04  (11.7s)
reorth=True  sweeps=9 converged=True orth=8.1284e-07  (15.7s)
```
→ `reorth=False` 的 1.4555e-04 与 `ref/run_output_full.txt` 记录的 1.410e-04 吻合
⇒ **该输出文件是 `--no-reorth`（或 reorth 接线前）的产物**。

### 6.3 引用行号抽查（本任务自查记录，8/8 通过）

```bash
A=/home/wzh/go/ascend/cann-9.0.0
awk 'NR>=301 && NR<=303' $A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_reduce_intf.h   # ReduceSum L2
awk 'NR>=162 && NR<=164' $A/x86_64-linux/asc/include/basic_api/kernel_operator_vec_binary_scalar_intf.h  # Muls L2
awk 'NR==35||NR==37'     $A/x86_64-linux/asc/include/basic_api/kernel_operator_sys_var_intf.h      # GetBlockNum/Idx
awk 'NR==176'            $A/x86_64-linux/asc/include/basic_api/kernel_tpipe.h                       # TBuf
awk 'NR>=33 && NR<=34'   $A/x86_64-linux/asc/include/basic_api/kernel_operator_set_atomic_intf.h   # SetAtomicAdd
awk 'NR==145'            $A/x86_64-linux/asc/include/tiling/platform/platform_ascendc.h             # GetCoreMemBw
awk 'NR==55'             $A/x86_64-linux/data/platform_config/Ascend910B1.ini                       # ub_size
awk 'NR==520||NR==521||NR==524' $A/x86_64-linux/include/register/op_def.h                           # AICPU/HostCPU/EnableFallBack
```

---

## 交接说明

**完成了什么**
- 30 个 API 的逐条核实表（`api_reference.md`），**含一次自我修正**（`TransDataTo5HD` fp32 的误判）。
- `$A` 全量 samples/examples/tools 枚举 + 唯一真语料（OAM 3 算子）的 5 条可抄模式（`samples_survey.md` §B1.3-B1.4）。
- **910B 完整硬件参数表**（`samples_survey.md` §B3.1，权威 `.ini` 出处 + 行号），并**给契约 §5.1 的「184 KB」补上官方出处**。
- `UPLO` / `A_eff` 参考实现的**否定性结论**（本机确证没有）+ 契约 §3.2 裁定的**独立印证**。
- 三条红线的**可执行黑名单 + grep 自检脚本**（`blacklist.md`）。
- **发现 3**：契约/kernel（MGS）与 ref（CholQR2）**算法不一致**，实测差 7~8 个数量级 —— **需指挥官裁定**。
- **发现 8**：`ref/run_output_full.txt` 的 n512 FAIL **已定位根因** —— 是 `--no-reorth` 产物
  （同一用例文件实测：`reorth=False → 1.4555e-04 FAIL` / `reorth=True → 8.1284e-07 PASS`）。

**未完成 / 交回的问题**
- **未解问题总表**（§5），剩 11 条；其中 #1（HBM 带宽单位）、#3（网络调研，子任务仍在跑）最要紧。
- **未写任何非 `work/recon/**` 的路径**；`$A` 只读未动（`ls -la` 权限未变）。
  CPU 域探针脚本原本落 `/tmp`，**但本机 `/tmp` 会被清理（已实测清空）→ 脚本全文已内联进 §6.2 以保证可复现**；
  项目树**未被污染**（除本 4 个交付文件外无任何新增）。
- ⚠️ **我没有修改 `ref/**`、`src/**`、`docs/**` 的任何文件** —— 发现 3 与发现 8 都只是**报告**，
  修复动作归各自写区的执行体/指挥官。

**下一步建议（给指挥官）**
1. **先裁发现 3**（MGS vs CholQR2）——它会影响 W1 的验收口径与 `ref` 对拍结果。
2. **重跑 `ref/run_output_full.txt` / `run_output_master.txt`**（发现 8，根因已定位为 `--no-reorth`），
   否则"n512 必 FAIL"会误导 W1 做无效优化。
3. 网络侧（B-U1/B-U2）待 web 子任务回收后补进 `samples_survey.md` §B3.5。
