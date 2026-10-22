# W1 交付：eigh kernel「UB 全驻 + Ascend C Vector API」单矩阵核心

> 写域：`work/kernel_ub/**` ｜ 契约基准：`docs/架构契约-官方原型.md`（§5.3/§5.4/§6 逐条对齐）
> 本文件记录：**设计依据 / 接口约定 / Vector 指令映射与 API 出处 / UB 预算 / 我实际跑过的命令与真实输出 / 未解问题**

---

## 0. 交付物清单

| 文件 | 作用 | 状态 |
|---|---|---|
| `linalg_eigh_ub.h` | **核心交付**：`EighUbSingleMatrix()`（冻结签名），Ascend C Vector API 实现 | ✅ 真 CANN 头编译 0 error；CPU 孪生真跑通 |
| `algo_reference.cpp` | 自证驱动：把**同一份头文件**经 `ub_sim.h` 在 g++ 下真实执行 + 配对表等价性检查 | ✅ g++ 编过、跑通、全 PASS |
| `ub_sim.h` | 测试用模拟层（Ascend C Vector API 子集，非交付件） | ✅ |
| `verify_vs_ref.py` | 与 `ref/jacobi_ref.py` 对拍 sweeps / λ（含判分口径 golden 比对） | ✅ |
| `cpu_twin_kernel.cpp` / `cpu_twin_main.cpp` / `build_cpu_twin.sh` | **CPU 域孪生真跑**（真 CANN 头 + tikicpulib，含 `vgather`） | ✅ n=8/17/20 全 PASS |
| `probe/` | 背景 worker 的 API 语义探针（含 `PROBE_RESULTS.md` + 原始日志） | ✅ 见 §4.5/§7 |

---

## 1. 一句话设计

**对称矩阵的两侧 Jacobi 里必有一侧是跨步访存，而 910B 没有 `Scatter`** →
整轮（round）粒度做"两步全矩阵遍历"：列侧（`A←A·J` 与 `Q←Q·J`）用**每行 1 次 `Gather`** 取"按本轮配对置换后的行副本"再整行向量合成（写回连续）；
行侧（`A←Jᵀ·A`）**逐对两整行连续运算，零 Gather**。
**热循环内没有一次 `GetValue/SetValue` 逐元素访问** —— 跨步访存只发生在 `Gather`。

---

## 2. 设计依据（事实，非推理）

| 事实 | 出处（本机实测/头文件） |
|---|---|
| 910B（dav_c220）**不支持 `Scatter`** | `asc/impl/basic_api/dav_c220/kernel_operator_vec_scatter_impl.h:39` → `ASCENDC_REPORT_NOT_SUPPORT(false, "Scatter")` |
| 910B **支持 `Gather`**（落到 `vgather`） | `asc/impl/basic_api/dav_c220/kernel_operator_vec_gather_impl.h:71`；CPU 孪生 `tools/cpudebug/include/stub_fun.h` 内有 `vgather` |
| `Gather` 的 `srcOffset` / `srcBaseAddr` 单位 = **字节** | probe 实测（`work/kernel_ub/probe/PROBE_RESULTS.md`，test 20/21/22/29） |
| Vector 指令的 tensor **起始地址必须 32B 对齐** | CPU 孪生实测报错：`kernel_npu_debug.h:109 CheckTensorAlignment ... current start address is 1156` |
| `DataCopy`（UB↔UB、UB↔GM）的 **count×sizeof(T) 必须 32B 对齐** | CPU 孪生实测：`kernel_operator_data_copy_intf_impl.h:745/799`；**NPU 域不报错、静默向下取整** |
| `Gather`(L2, fp32) count 硬上限 **16320**，超出静默出错（`uint8 repeatTime` 截断） | probe test 49/52/61/66；impl `kernel_operator_vec_gather_intf_impl.h:197-198` |
| CPU 孪生里 `KERNEL_TASK_TYPE_DEFAULT(AIV_ONLY)` **不生效**，AIC 会照写 GM 覆盖结果 | probe test 8 → **必须 `if ASCEND_IS_AIV` 门控** |

---

## 3. 算法对齐（契约 §5.3 / §5.4 / §6）

* 配对：**与 `ref/jacobi_ref.py::_round_robin_rounds` 逐对同序**。头文件里 `PartnerOf()` 是该表按"矩阵位置"表述的**闭式等价**（便于向量化），等价性由 `algo_reference.cpp::CheckPairTable` 对 **n=1..48 的全部轮次逐对**比对（见 §6 T1）。
* 旋转：`tau=(aqq−app)/(2apq)`、`t=sign(tau)/(|tau|+hypot(1,tau))`、`c=1/√(1+t²)`、`s=t·c`；`apq==0 → (t,c,s)=(0,1,0)` 短路。
* **A 与 Q 施加同一个 J**：整轮内 A/Q 共用同一套位置索引 (cvec, svec) 与同一置换。
* 2×2 块用轮前的 `(app,aqq,apq)` 精确修正：`app−t·apq`、`aqq+t·apq`、`a_pq=0`（与参考实现同口径）。
* **MGS 重正交（契约 §6，必需）**：转置 Q（n 次 Gather + 连续写）→ 列变行 → MGS 主体全程连续向量运算 → 转置回。**未做任何"省 MGS"的变体。**
* 排序：稳定插入排序（与 `np.argsort(kind="stable")` 同稳定性）+ Q 列同步置换（按列序 Gather 出整行 → 连续写回）。
* 收敛判据（与参考实现同口径，轮首判）：`sqrt(Σ_{i≠j}A_ij²) ≤ tol·‖A_eff‖_F`。

---

## 4. Vector 指令映射表 + API 出处

### 4.1 映射表

| 算法步骤 | 之前（src/ 逐元素版） | 本版（Vector API） |
|---|---|---|
| 载入/初值 | `SetValue` 逐元素 | `Duplicate` + O(n) 对角置位 |
| 收敛判据 Σ_{i≠j}A² | 热循环内 `2·apq²` 逐对累加 | 逐行 `Mul`(行²) + 64 路 `Add` 累加 + `WholeReduceSum` |
| ‖A‖_F | 逐元素 | 同上（逐行） |
| 旋转参数 (tau,t,c,s) | 逐对标量 | **整轮向量化**：`Sub/Muls/Div/Abs/Max/Min/Adds/Sqrt/Mul`（含 sign(0)=+1 的无分支写法，见 §4.2） |
| 列侧 `A←A·J`、`Q←Q·J` | 逐元素 strided | **每行 1 次 `Gather`（整行置换副本）+ `Mul/Mul/Add` + `DataCopy` 整行写回** |
| 行侧 `A←Jᵀ·A` | 逐元素 strided | **逐对两整行 `Muls/Muls/Sub`、`Muls/Muls/Add` + `DataCopy`**（零 Gather） |
| MGS | 逐元素三重循环 | 转置(Gather) + `Mul`+`WholeReduceSum` 点积 + `Muls/Sub` 正交化 + `Muls` 归一化 |
| 排序后 Q 列置换 | 逐元素 strided 交换 | 按列序 `Gather` 出整行 + `DataCopy` 回写 |
| 偏移表 | — | 浮点算 + `Cast(int32)` → `ReinterpretCast<uint32_t>` |

### 4.2 两个"无分支"惯用法（避免引入 `Compare/Select`）

```
sgn(x)  = x / (|x| + TINY)      ∈ {−1,0,+1}      // |x| 正常数时精确 ±1
unit(x) = 1 − |sgn(x)|          ∈ {0,1}          // x==0 -> 1
```
用途：① `sign(tau)` 取 +1@tau=0（对齐参考实现约定）；② `apq==0` 把旋转短路成 (c,s)=(1,0)；
③ 整数分支（`t0<0` / `i==0` / `u1>=base` / `partner>=n` / `x==base`）全部退化成 ±1 再取正部。
`hypot(1,τ)` 用 `m=max(1,|τ|)`、`s=min(1,|τ|)`、`h=m·√(1+(s/m)²)`（**必须用 s/m**；写成 τ/m 时 |τ|>1 会算错旋转角 —— 这是实测抓到的真 bug，见 §8）。

### 4.3 API 出处（`$ASCEND_HOME_PATH` = `/home/wzh/go/ascend/cann-9.0.0`，路径前缀 `x86_64-linux/asc/`）

| API | 出处（文件:行） |
|---|---|
| `Add` / `Sub` / `Mul` / `Div` / `Max` / `Min` | `include/basic_api/kernel_operator_vec_binary_intf.h:57,97,137,178,276,316` |
| `Adds` / `Muls` | `include/basic_api/kernel_operator_vec_binary_scalar_intf.h:53,124` |
| `Duplicate` | `include/basic_api/kernel_operator_vec_duplicate_intf.h:47`（count 形式在 :62） |
| `Abs` / `Sqrt` | `include/basic_api/kernel_operator_vec_unary_intf.h:174,307`（count 形式 :188,:330） |
| `WholeReduceSum`（L0, mask-count） | `include/basic_api/kernel_operator_vec_reduce_intf.h:145/150`；impl `impl/basic_api/dav_c220/kernel_operator_vec_reduce_impl.h:270`（`vcadd`） |
| `Gather`（L2, count） | `include/basic_api/kernel_operator_vec_gather_intf.h:92`；L0 形式 :62/:78；impl `impl/basic_api/dav_c220/kernel_operator_vec_gather_impl.h:71`（`vgather`） |
| `Cast`（float→int32） | `include/basic_api/kernel_operator_vec_vconv_intf.h:55`；impl `impl/basic_api/dav_c220/kernel_operator_vec_vconv_impl.h:801+` |
| `DataCopy`（UB↔UB / UB↔GM，count 形式） | `include/interface/kernel_operator_data_copy_intf.h:93,141,247,289` |
| `LocalTensor::{GetValue,SetValue,operator[],ReinterpretCast}` | `include/basic_api/kernel_tensor.h:246,249,148`（SetValue 为 **const 成员**） |
| `RoundMode::CAST_ROUND` | `include/basic_api/kernel_operator_vec_vconv_intf.h`（枚举定义于 `include/interface/kernel_type.h` 系） |

### 4.4 32B 对齐约定（**本版必须遵守**）

真机/CPU 孪生实测：Vector 指令的 tensor 起始地址必须 32B 对齐；`DataCopy` 的 count×4B 也必须 32B 对齐。
因此内核内部统一使用**行距 `ld = ceil(n/8)*8`**：

```cpp
EighUbLeadingDim(n)     == (n+7)/8*8
EighUbRequiredElems(n)  == n * ld          // A / Q 需按此元素数分配
EighUbScratchFloats(n)  == 44*ld + 256     // Q 缓冲区尾部需再留这么多 float 做小暂存区
```
`n` 为 8 的倍数时 `ld == n`，与"`i*n+j` 行主序"的旧约定**完全一致**（§9 的 n 扫描点里 8/32/64/96/128/192/256/512 都属于这一类）。

### 4.5 Gather 语义与限制（probe 实测）

* `srcOffset[]` 与 `srcBaseAddr` **都是字节**；偏移可任意（无对齐要求，probe 用 2047 字节偏移也能读）。
* count 硬上限 **16320**（fp32）。本实现每行 gather 的 count = n ≤ 512 → 安全。
* src 尺寸下限：`(count/64)*32 + 224` 字节。**n 很小时要注意**：`count=n` 时要求 src ≥ 224 字节，
  故 **A 的 LocalTensor 建议至少分配 56 个 float**（n≥8 时 n*ld*4 ≥ 224 自动满足）。

---

## 5. UB 预算（实测口径）

| 项 | n=128 | 说明 |
|---|---|---|
| A | 128×128×4 = 64 KB（需 `n*ld`，n=128 时 ld=128） | 进为 A_eff；返回前被复用为转置暂存区 |
| Q | 64 KB + 小暂存区 | 出为特征向量 |
| 小暂存区 `EighUbScratchFloats(128)` | 44·128+256 = 5888 float = 23 KB | 见头文件段表 |
| 合计 | **≈151 KB < 184 KB**（`TOTAL_UB_SIZE = 192 KB`，`kernel_utils_constants.h:124`） | 契约 §5.1 的 UB_N_MAX=128 成立 |
| n=512（超出 UB 全驻） | 64·512·... 远超 184 KB | **不适用**，走 W2 的 GM 分块路径 |

---

## 6. 我实际跑过的命令与真实输出

> 本机 `/tmp` 是**每次 bash 调用全新 tmpfs**，所以"构建+运行"必须在同一次调用内完成。

### T1 配对表等价性（契约 §5.3"逐对同序"）

```bash
cd /home/wzh/go/cannjudge/eigh/work/kernel_ub
mkdir -p /tmp/ub_w1 && g++ -std=c++17 -O2 -DEIGH_UB_SIM=1 -I. algo_reference.cpp -o /tmp/ub_w1/ar
cd /tmp/ub_w1 && ./ar
```
```
=== T1 配对表等价性（闭式 partner 公式 vs ref/jacobi_ref.py::_round_robin_rounds）===
  n=1..48 全部轮次逐对比对：PASS（不一致 0 处）
```
（另外校验了"对内互为 partner（对合）"与"同轮各对不相交"。）

### T2 算法自证（**同一份 `linalg_eigh_ub.h` 源码**经 `ub_sim` 执行）

```
=== T2 算法自证（同一份 linalg_eigh_ub.h 源码经 ub_sim 执行）===
case               n  sweeps  rotations        orth       recon      asc note
rand               1       0          0   0.000e+00   0.000e+00        Y random symmetric
rand               2       1          1   1.969e-08   5.938e-08        Y random symmetric
rand               3       2          6   1.517e-07   1.627e-07        Y random symmetric
rand               4       3         18   2.393e-07   1.495e-07        Y random symmetric
rand               5       4         40   3.600e-07   3.316e-07        Y random symmetric
rand               6       4         60   2.511e-07   3.489e-07        Y random symmetric
rand               7       4         84   2.261e-07   3.451e-07        Y random symmetric
rand               8       4        112   2.976e-07   3.158e-07        Y random symmetric
rand               9       5        180   3.329e-07   4.779e-07        Y random symmetric
rand              16       5        600   4.663e-07   5.686e-07        Y random symmetric
rand              17       6        816   4.901e-07   5.915e-07        Y random symmetric
rand              32       6       2976   9.518e-07   8.400e-07        Y random symmetric
rand              33       6       3168   8.719e-07   7.720e-07        Y random symmetric
rand              64       7      14112   1.557e-06   1.358e-06        Y random symmetric
rand             100       7      34650   2.098e-06   2.152e-06        Y random symmetric
rand             128       7      56896   2.595e-06   2.599e-06        Y random symmetric
block8             8       1          3   3.234e-07   1.261e-07        Y analytic lambda 1,2,3,3,3,4,7,9
diag12            12       0          0   0.000e+00   0.000e+00        Y diagonal (all-trivial rounds skipped)
rep10             10       1          5   4.249e-07   1.344e-07        Y repeated eigenvalues
diag5              5       0          0   0.000e+00   0.000e+00        Y already converged -> 0 sweep expected

=== 结论：全部 PASS ===
```
* `orth = ‖QᵀQ−I‖_F`、`recon = ‖A_eff−QΛQᵀ‖_F/‖A_eff‖_F`，门槛均为 **1e-4** → 最大实测 2.6e-6，**~38× 余量**。
* `diag12/diag5` 的 `sweeps=0` 是"整轮全平凡（apq 全 0）→ 跳过该轮"优化命中（对角/已收敛输入）。
* `block8` 的 `rotations=3` 而非 4：其中一块是重根 λ=(3,3)，其非对角元构造上就是 0 → 平凡对不计旋转 ✓。

### T3 与 `ref/jacobi_ref.py` 对拍（契约 §10 验收门 3）

```bash
python3 /home/wzh/go/cannjudge/eigh/work/kernel_ub/verify_vs_ref.py /tmp/ub_w1_cases   # 与 ./ar 同一次调用
```
```
case                   n sw_k sw_ref d_sw dlam(k,ref)  scaled_k scaled_ref  recon_ref  verdict
case_block8_n8         8    1      1    0   0.000e+00     0.000      0.000  1.470e-08  PASS
case_diag12_n12       12    0      0    0   0.000e+00     0.000      0.000  0.000e+00  PASS
case_rand_n1           1    0      0    0   4.844e-10     0.000      0.000  2.811e-09  PASS
case_rand_n100       100    7      7    0   3.624e-05     0.032      0.014  1.302e-06  PASS
case_rand_n128       128    7      7    0   3.626e-05     0.030      0.018  1.492e-06  PASS
case_rand_n16         16    5      5    0   1.426e-06     0.003      0.003  3.493e-07  PASS
case_rand_n17         17    6      6    0   1.904e-06     0.005      0.003  3.762e-07  PASS
case_rand_n2           2    1      1    0   1.185e-07     0.000      0.000  4.917e-08  PASS
case_rand_n3           3    2      2    0   4.746e-10     0.000      0.000  8.312e-08  PASS
case_rand_n32         32    6      6    0   2.860e-06     0.005      0.005  6.005e-07  PASS
case_rand_n33         33    6      6    0   3.828e-06     0.005      0.006  5.990e-07  PASS
case_rand_n4           4    3      3    0   3.009e-08     0.000      0.000  1.002e-07  PASS
case_rand_n5           5    4      4    0   2.337e-07     0.001      0.001  1.910e-07  PASS
case_rand_n6           6    4      4    0   7.186e-07     0.001      0.001  2.714e-07  PASS
case_rand_n64         64    7      7    0   1.149e-05     0.008      0.008  8.911e-07  PASS
case_rand_n7           7    4      4    0   2.423e-07     0.001      0.001  2.274e-07  PASS
case_rand_n8           8    4      4    0   4.740e-07     0.002      0.001  2.264e-07  PASS
case_rand_n9           9    5      5    0   9.572e-07     0.002      0.002  2.411e-07  PASS
case_rep10_n10        10    1      1    0   0.000e+00     0.000      0.000  3.423e-08  PASS

对拍结论：全部 PASS
```
* **`d_sw = 0`：19/19 用例 sweeps 与参考实现完全一致**（契约容忍 ±1）。
* `scaled_k`：kernel 的 λ 相对 **float64 golden**（scipy）的判分口径误差（`max(|Δλ|/(1e-4+1e-4|λ_g|))`）→ 最大 **0.032 ≪ 1**（即判分门槛 1e-4 上有 ~30× 余量）。
* `dlam(k,ref)`：kernel 与 Python 参考的**相互** λ 差。n≥64 时到 3.6e-5，**超过契约写的"1e-5 内"**：
  两者都是 fp32 实现，参考的 (c,s) 用 fp64 算完再落 fp32，而 kernel 纯 fp32；该差值就是这部分舍入累积
  （同表 `scaled_k/scaled_ref` 两者都在判分门槛内，说明**不是误差超标**）。**这是需要指挥官裁定口径的一条**，见 §7。

### C 真 CANN 头编译（0 error）

```bash
g++ -std=c++17 $INC $DEF -w -c cpu_twin_kernel.cpp -o /tmp/ubchk/ub_check.o
#  INC/DEF 同 build_cpu_twin.sh（-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201）
```
```
COMPILE_RC=0   errors=0  warnings=0
OBJECT BUILT OK   (1033328 bytes)
```

### D CPU 域孪生真跑（真 CANN 头 + `vgather`）

```bash
bash /home/wzh/go/cannjudge/eigh/work/kernel_ub/build_cpu_twin.sh
```
```
[1/3] compile kernel (W1 header, real CANN headers + Ascend C Vector API)
[2/3] compile host
[3/3] link + run
--- case block8-analytic  n=8    attempts=1 sweeps=1 rotations=3
[host] non-descending: PASS ; lambda max|err| vs analytic = 0.000e+00 PASS
       w[0..2]= 1.000000 2.000000 3.000000  |  sweeps=1 rotations=3 (pair slots=28)
       ||Q^T Q - I||_F = 2.212e-07 PASS ; recon = 1.227e-07 PASS
--- case rand-n17         n=17   attempts=1 sweeps=6 rotations=816
[host] non-descending: PASS
       ||Q^T Q - I||_F = 4.372e-07 PASS ; recon = 5.504e-07 PASS
--- case rand-n20         n=20   attempts=1 sweeps=5 rotations=950
[host] non-descending: PASS
       ||Q^T Q - I||_F = 5.178e-07 PASS ; recon = 5.616e-07 PASS
```
* n=17/20 是**非 8 倍数**（`ld>n`），专门用来验证 §4.4 的 32B 对齐修正；两者都真跑 PASS。
* `rotations=816/950` = `sweeps·n(n−1)/2` 实测计数；n=8 时 3（另一块重根 → 平凡对不计）。

---

## 7. 未解问题 / 交接注意（诚实清单）

1. **真机（910B）未跑**。已做的：真 CANN 头编译 0 error、CPU 孪生（tikicpulib）真跑。
   未做的：ASC 代码生成路径的实例化（`tiling_key` 模板）、真机 AIV 行为、GM 实际吞吐。
2. **契约 §10 验收门 3 的"λ 一致 1e-5"在 n≥64 不满足**（实测 1.1e-5 ~ 3.6e-5）。
   原因见 §6-T3；判分门槛（vs float64 golden 的 1e-4）有 ~30× 余量。
   **请指挥官裁定**：是把该门限放宽到 fp32 合理量级（如 1e-4 或 5e-5），还是要求 kernel 侧提高旋转参数精度（需 fp64 或补偿算法）。
3. **接口约定的两处"调用方须知"**（已在头文件注释中写明）：
   * A/Q 需按 `EighUbRequiredElems(n)` 分配（32B 对齐行距 `ld`）；`n%8!=0` 时 `ld>n`。
   * **A 的缓冲区在返回前被复用为转置暂存区**（`A_eff` 内容被破坏）；需要保留请用 `EighUbSingleMatrixEx` 显式传 `scratchN2`。
   * A 的填充列 `[n, ld)` 内容任意但**必须是有限值**（不建议留 NaN/Inf）。
4. **CPU 域集成坑（会坑到 W4）**：
   * 必须 `if ASCEND_IS_AIV { ... }` 门控调用，否则 AIC fork 出的进程会用全 0 覆盖 GM 输出；
   * GM→UB 装载成"行距 ld 的填充布局"时，**逐行 DataCopy 会因 count/地址非 32B 对齐被拒**（真机静默截断）→ 用 `DataCopyPad`（字节粒度）或让 host 直接给填充布局的 GM（本仓 harness 用的是后者）；
   * `Gather` 的 count 上限 16320、src ≥ `(count/64)*32+224` 字节（§4.5）。
5. **性能尚未测定**（契约 §9 的 L1 真值指标需 W5 在 CPU 域/真机测）。
   本版相对逐元素版的**结构性**改善：热循环内零 `GetValue/SetValue`；列侧跨步访存由 O(n³) 次标量访问变为 **O(n²) 次 `Gather` 向量指令**（每轮 2n 次：A、Q 各 n 次）；行侧与 MGS 主体全程连续向量运算。
   代价模型：每 sweep 约 `2n³` 次 gather 元素 + `~8n³` 次连续元素运算；MGS 约 `1.5n³` 次连续元素运算。
6. **可继续优化（未做）**：
   * 列侧/行侧合并为一次全矩阵 4 项合成（可省一次全矩阵遍历，但需多一份 n*ld 暂存）；
   * `PartnerOf`/偏移表已向量化，但 `piF` 的读取与每对 4 次标量写仍在 Pass A 循环里（每轮 O(n) 次标量，占比小）；
   * 排序仍为 O(n²) 标量插入排序（n ≤ 128 时可接受；§9 的 n=512 需换向量化排序或交给 W2）；
   * MGS 点积的"每 dot 一次 WholeReduceSum + ≤8 次标量尾部相加"，可改为更大批量的归约。
7. **`probe/PROBE_RESULTS.md` 里标注为 UNKNOWN 的项**（如真机是否也把 `count≥16384` 的 Gather 静默截断）本轮未解，不猜。

---

## 8. 自证过程中抓到并修掉的真 bug（8 个，全部有复现证据）

> 这些不是"应该没问题"的推理，而是**跑了才暴露**的：每一条都是 §6 某层验证从 FAIL 变 PASS 的直接原因。

| # | Bug | 症状 | 修法 |
|---|---|---|---|
| 1 | 向量化取模只处理了 `t0<0`，漏了 `t0==base` 的上溢分支 | n=2 起配对全错、rotations=0 | 补一次条件减 base（`... 2b-1` 注释处） |
| 2 | `BoolOfIntZ` 算的是 `(v>=0)`，却在两处当 `(v<0)` 用 | partner 全错（pi 变成 −x） | 新增 `BoolOfNegIntZ` 并改正两处调用 |
| 3 | 防溢出的 `hypot` 写成 `m·√(1+(τ/m)²)`（m=max(1,\|τ\|)） | \|τ\|>1 时旋转角错 → A 不收敛/Frobenius 不守恒 | 改为 `m·√(1+(s/m)²)`，`s=min(1,\|τ\|)` |
| 4 | **完全漏了 `Q←Q·J` 的累积** | orth 很小但 recon≈1.4（Q 恒为 I） | Pass B 里对 A/Q 施加同一套 (cvec,svec) 与置换 |
| 5 | Pass A 用了**带符号**的 `svec`（应为无符号 s） | 把 `Jᵀ` 写成了 `J` → 矩阵失去对称性、谱不对 | 单独保存无符号 `srawF` 供行侧使用 |
| 6 | 排序后的列置换用"就地两两交换" | 2-轮换会换两次、一般轮换不成立 | 改为"按列序 `Gather` 出整行 + 连续写回" |
| 7 | 收敛判据用 `ΣA²−Σdiag²`（float32 大数相减抵消） | n=16/32/100 永远判不收敛（跑满 100 sweeps） | 改为逐行"平方后精确剔除对角元再累加" |
| 8 | 64 路归约累加器被 `Add(acc,acc,prod,n)` 越界写入（n>64） | n=100/128 段错误 | 按 ≤64 分块累加 |
| 9 | **行距直接用 n**（非 8 倍数时行视图地址非 32B 对齐）+ 行 `DataCopy` count=n | CPU 孪生 `CheckTensorAlignment`/`DataCopyCheck` 直接 abort（真机静默截断） | 引入 `ld=ceil(n/8)*8` 行距与对齐 count（§4.4） |

---

## 9. 复现清单（三条命令）

```bash
# 1) 算法自证 + 与参考对拍（同一次 bash 调用内完成，因 /tmp 每次调用都是新的）
cd /home/wzh/go/cannjudge/eigh/work/kernel_ub && mkdir -p /tmp/ub_w1 && \
  g++ -std=c++17 -O2 -DEIGH_UB_SIM=1 -I. algo_reference.cpp -o /tmp/ub_w1/ar && \
  (cd /tmp/ub_w1 && ./ar) && \
  /home/wzh/go/cannjudge/pyvenv/bin/python verify_vs_ref.py /tmp/ub_w1_cases

# 2) CPU 域孪生真跑（真 CANN 头 + vgather）
bash /home/wzh/go/cannjudge/eigh/work/kernel_ub/build_cpu_twin.sh

# 3) API 语义探针（Gather 偏移单位 / count 上限 / CPU 域门控坑）
bash /home/wzh/go/cannjudge/eigh/work/kernel_ub/probe/build.sh /tmp/w1_probe_build
```
