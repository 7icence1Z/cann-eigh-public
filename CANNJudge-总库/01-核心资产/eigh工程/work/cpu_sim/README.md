# W4 · eigh CPU 仿真 harness（官方模板形态，tikicpulib）

> 写域 `work/cpu_sim/**` · 依据 `docs/架构契约-官方原型.md`（§2 判据 / §3.3 入口 / §7 纪律 / §9 指标口径）
> 参考 `src/tests/cpu_twin_main.cpp`（已跑通的 CPU 域 harness 形态）

## 0. 一句话结论

能在 CPU 域**直接跑官方模板形态的 kernel 入口**（`template <typename DT_A> __global__ __aicore__ void
linalg_eigh(GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR, GM_ADDR)`，含 `REGISTER_TILING_DEFAULT` +
`GET_TILING_DATA_WITH_STRUCT`），产出**三项判据 + 真值指标**；并且**定住了那条被误诊的仿真器缺陷** ——
它不是"子进程写 GM 父进程读不到"，而是 **`ICPU_RUN_KF` 让 AIC 与 AIV 并发执行同一份 kernel，
而 CPU 仿真的 UB 是跨进程同址共享的**（实测证据见 §3）。

---

## 1. 交付清单

```
work/cpu_sim/
├── cpu_sim_main.cpp              # ★ harness host 主程序（tiling 注入 / 重试 / 判据 / 指标）
├── build_and_run.sh              # ★ 一键构建 + 运行（g++ 直编，无 cmake）
├── README.md                     # ★ 本文件
├── cpu_sim_metrics.h             # kernel↔host 的**真值指标**回传结构（经 workspace 形参）
├── ref_kernel/                   # ★ 自证桩 kernel（官方模板形态）
│   ├── linalg_eigh_stub.cpp      #   template class + REGISTER_TILING_DEFAULT + 模板入口
│   └── linalg_eigh_tiling.h      #   契约 §3.1 tiling 结构（length 在首位）
├── shim/
│   └── cpu_sim_tiling_shim.h     # GET_TILING_DATA_WITH_STRUCT 的 g++ 兜底（仅 -include 到 kernel TU）
├── tools/                        # 取证探针（复现/定位仿真器缺陷，非提交件）
│   ├── probe_fork.cpp            #   fork 模型 + 回读丢失率
│   ├── probe_fork2.cpp           #   ★ 真因定位：5 用例 × N 轮对照
│   ├── probe_where.cpp           #   GM / UB 地址对照
│   └── probe_overlap.cpp         #   UB 容量与越界清零检验
└── logs/                         # 本 README 引用的**原始 stdout 存档**（非仿真器运行产物；
                                  #   cceprint/ npuchk/ stub_reg.log 一律落 /tmp，见 §6）
```

**未改动任何官方文件**：`official-template/**`、`src/**` 只读未写；也没有 shadow 任何 CANN 头文件。

---

## 2. 复现命令与真实输出

### 2.1 环境

```bash
source /home/wzh/go/ascend/cann/set_env.sh     # ASCEND_HOME_PATH=/home/wzh/go/ascend/cann-9.0.0
```

### 2.2 桩 kernel，n=8，2×2 块对角（λ 闭式可核）

```bash
bash work/cpu_sim/build_and_run.sh --kernel=stub --n=8 --case=blocks
```
```
[1/2] 编译
      kernel     = stub(官方形态桩)
      tiling 真源 = /home/wzh/go/cannjudge/eigh/work/cpu_sim/ref_kernel/linalg_eigh_tiling.h
      build dir  = /tmp/eigh_cpu_sim_build
[2/2] 运行（cwd=/tmp/eigh_cpu_sim_build —— cceprint/ npuchk/ stub_reg.log 落 /tmp，不污染项目树）
[cfg] cwd=/tmp  （cceprint/ npuchk/ stub_reg.log 落在此处）
=== eigh CPU 仿真 harness (tikicpulib) ===
[cfg] n=8 batch=1 uplo=L cores=1 tol=1e-06 maxSweeps=100 ubMode=0 kernelMode=aiv retries=8
[cfg] sizeof(LinalgEighTilingData)=52 bytes（host/kernel 共享契约）
[run] launching kernel (attempt 1/8) ...
[SUCCESS][CORE_0][pid 166] exit success!
[run] attempts=1  cores_with_metrics=1/1  V_nontrivial=yes
[run] cpu_wall_ms min=158.893 mean=158.893 over 1 ok-run(s)   ⚠️ CPU 仿真墙钟，非真机性能，仅供相对比较
--- 真值指标（kernel 侧计数，非仿真器性能计数器）---
    [口径] 多 batch / 多核时：计数类为**求和**，ub_peak 为 max，norm_A/off_norm 为 max
[metric] sweeps        = 2        (扫描轮数，真值)
[metric] rotations     = 4        (实际 Jacobi 旋转次数，真值)
[metric] flops         = 1496        (乘/加各计 1，真值计数)
[metric] gm_bytes      = 432        (GM 逻辑访问字节，真值计数，未计 cache line 放大)
[metric] ub_peak       = 544 bytes   (InitBuffer 声明量，真值)
[metric] off_diag_iters= 56        (收敛判据迭代次数)
[metric] off_norm_final= 0.000000e+00  norm_A=1.067708e+01  (收敛判据 off<=tol*normA=1.06771e-05)
[metric] batch_done    = 1 / 1
[metric] flops_model   = 384        (契约 §9 口径 12n*rotations，供对拍)
--- 三项判据（口径：TASK-BRIEF §1.1 / ref/run_check.py）---
[crit1] 非降序排序                                          PASS
[crit2] ||Q^T Q - I||_F                    = 3.800242e-07  (<=1e-4)  PASS
[crit3] ||A_eff - Q L Q^T||_F/||A_eff||_F   = 1.343589e-07  (<=1e-4)  PASS
[crit4] max|dlam| = 0.000000e+00 ; scaled = 0.000000e+00 (<=1)  PASS
[verdict] ALL PASS
--- 明细（n<=16 才打印）---
[host] w = -0.500000 0.500000 1.500000 2.500000 3.500000 4.500000 5.500000 6.500000
[gold] w = -0.500000 0.500000 1.500000 2.500000 3.500000 4.500000 5.500000 6.500000   (fp64 独立参考)
```

> **交叉校验**：`crit2 = 3.800242e-07`、`crit3 = 1.343589e-07` 与 `docs/验证-CPU域端到端.md` 记录的
> `src/tests/cpu_twin_main.cpp` 输出**逐位相同** —— 两条独立链路（自研骨架 vs 本官方形态 harness）
> 在同一算法上互证。
> 原始存档：`logs/02_stub_n8_blocks.txt`

### 2.3 n=100（跨过 MGS 关键点）

```bash
bash work/cpu_sim/build_and_run.sh --kernel=stub --n=100 --case=random
```
```
[cfg] n=100 batch=1 uplo=L cores=1 tol=1e-06 maxSweeps=100 ubMode=0 kernelMode=aiv retries=8
[run] attempts=1  cores_with_metrics=1/1  V_nontrivial=yes
[run] cpu_wall_ms min=226.983 mean=226.983 over 1 ok-run(s)   ⚠️ CPU 仿真墙钟，非真机性能，仅供相对比较
[metric] sweeps        = 8           [metric] rotations = 39600
[metric] flops         = 49767600    [metric] gm_bytes  = 60600
[metric] ub_peak       = 80400 bytes [metric] flops_model = 47520000
[crit1] 非降序排序                                          PASS
[crit2] ||Q^T Q - I||_F                    = 2.399298e-06  (<=1e-4)  PASS
[crit3] ||A_eff - Q L Q^T||_F/||A_eff||_F   = 1.800725e-06  (<=1e-4)  PASS
[crit4] max|dlam| = 4.289588e-06 ; scaled = 9.412433e-03 (<=1)  PASS
[verdict] ALL PASS
```
原始存档：`logs/04_n100_random.txt`

### 2.4 多 batch × 多核（batch=4, cores=4）

```bash
bash work/cpu_sim/build_and_run.sh --kernel=stub --n=8 --batch=4 --cores=4 --case=random
```
```
[cfg] n=8 batch=4 uplo=L cores=4 ...
[run] attempts=1  cores_with_metrics=4/4  V_nontrivial=yes
[metric] batch_done    = 4 / 4
[crit2] ||Q^T Q - I||_F                    = 3.495298e-07  PASS
[crit3] ||A_eff - Q L Q^T||_F/||A_eff||_F   = 3.950790e-07  PASS
[verdict] ALL PASS
```
聚合指标与 `--cores=1` **完全一致**（sweeps 22 / rotations 615 / flops 67082），说明按 `batch`
分核后每核结果与单核串行等价。原始存档：`logs/05_batch4_cores4.txt`

### 2.5 降级自证：官方空骨架

W1/W2 未就绪时，harness 也必须能证明**链路本身是通的**。`--kernel=official` 直接编译
`official-template/op_kernel/linalg_eigh.cpp`（**原文件一字未改**）：

```bash
bash work/cpu_sim/build_and_run.sh --kernel=official --n=8 --case=random
```
```
      kernel     = official(官方空骨架)
      tiling 真源 = .../official-template/op_kernel/linalg_eigh_tiling.h
      实例化包装 = /tmp/eigh_cpu_sim_build/kernel_inst.cpp  （补 linalg_eigh<float> 显式实例化）
[SUCCESS][CORE_0][pid 100] exit success!
[run] 无产出 —— --allow-empty 已开启（官方空骨架 Init/Process 为空，符合预期）
[run] attempts=2  cores_with_metrics=0/1  V_nontrivial=no
[verdict] SKIPPED（--allow-empty：kernel 未产出，判据不适用）
```

**这条自证证明了什么**：① 官方 `linalg_eigh.cpp` 能在纯 g++ 下**编译**；
② 模板入口能**链接**（harness 侧补显式实例化，不动原件）；
③ tiling 结构体能通过 `GET_TILING_DATA_WITH_STRUCT` **注入并读出**；
④ 核函数在仿真器里**真的被 fork 并 exit success**。
**没证明什么**：官方空骨架的 `Init/Process` 是空的，所以**没有任何数值产出** —— 判据记为 SKIPPED，
不记为 PASS。原始存档：`logs/01_official_skeleton.txt`

---

## 3. ★ 仿真器缺陷：真因不是"GM 回读丢失"，是 **AIC/AIV 并发 + UB 跨进程同址**

### 3.1 先纠正一个流传的说法

`docs/验证-CPU域端到端.md` §3.3 把症状记作"**子进程写 GM，父进程间歇读不到**（fork/COW）"。
本 harness 用对照实验**否证**了这个机制：

| 用例（`tools/probe_fork2.cpp`，各 30 轮） | 用 UB？ | `SetKernelMode` | 坏结果 |
|---|---|---|---|
| A `gm_only_default` | ✗ 纯 GM | 默认(MIX) | **0 / 30** |
| B `with_ub_default` | ✓ | 默认(MIX) | **18 / 30** ← 复现症状 |
| C `with_ub_AIVMODE` | ✓ | **AIV_MODE** | **0 / 30** |
| D `gm_only_AIVMODE` | ✗ | AIV_MODE | **0 / 30** |
| E `with_ub_coreguard`（kernel 内 `if (g_coreType!=2) return;`） | ✓ | 默认(MIX) | **0 / 30** |

→ **纯 GM 的 kernel 一次都没丢过数据**（A/D 共 60 轮 0 失败）。"子进程写 GM 父进程读不到"
这个说法**不成立**。真正的分界是 **kernel 用不用 UB**。原始存档：`logs/06_probe_fork2.txt`

### 3.2 真因

1. **`ICPU_RUN_KF` 在 `numBlocks=N` 时 fork 出 2N 个进程**（N×AIC + N×AIV），二者**同时**执行同一份
   kernel。实测（`tools/probe_fork.cpp`，numBlocks=1）：

   ```
   [probe-kernel] pid=45 coreType=1 blockIdx=0 blockNum=1   # AIC_0
   [probe-kernel] pid=46 coreType=2 blockIdx=0 blockNum=1   # AIV_0  ← 与 AIC_0 同 blockIdx
   [probe-kernel] pid=47 coreType=2 blockIdx=1 blockNum=1   # AIV_1
   ```
   `ICPU_RUN_KF` **不会**调用 `SetKernelMode`（只有 `AscCPUKernelLaunch` 会从 stub 注册表里查）。

2. **UB 与 GM 在同一块共享映射里，且 UB 在所有 fork 出的进程里虚拟地址完全相同**。
   实测（`tools/probe_where.cpp`）三个进程打印的 UB tensor 地址**逐位相同**：

   ```
   [where] pid=49 coreType=1 bi=0  out=71ba0f56f000 ubBase=0
   [where] pid=49 ubTensorAddr=71ba0d5bf010
   [where] pid=50 coreType=2 bi=0  out=71ba0f56f000 ubTensorAddr=71ba0d5bf010   ← 与 AIC_0 同一块 UB
   [where] pid=51 coreType=2 bi=1  out=71ba0f56f000 ubTensorAddr=71ba0d5bf010
   ```

→ **AIC_0 与 AIV_0 同一 blockIdx ⇒ 同一 UB 基址 ⇒ 并发写同一批 UB 字节**。
观测到的两种后果都出现过：
* 静默错误：结果**全 0**，而**所有核都打印 `exit success`**（不是崩溃）；
* 硬崩溃：在本 harness 的桩 kernel 上抓到过一次 `SIGSEGV`，backtrace 落在
  `KernelLinalgEigh<float>::Process()`（`logs/08_retry_evidence.txt` 同族现象）。

> 诚实边界：UB **为什么**跨进程同址（闭源 `libascendc_acl_stub.so` 内部的 arena 实现）
> **未进一步定位**。上面写的是"实测到的行为"，不是"读源码得到的机制"。但结论
> ——**默认 MIX 模式下多核并发共用 UB，不能用来跑任何用 UB 的 kernel**——是被 30 轮对照直接支持的。

### 3.3 处置（三层，全部实测有效）

| 层 | 做法 | 效果 |
|---|---|---|
| **① 根因修复** | 启动前 `AscendC::SetKernelMode(::KernelMode::AIV_MODE)` | 裸失败率 **12/30 → 0/30**（同一 binary、同一输入） |
| **② kernel 侧守卫** | `if (::g_coreType != 2) return;`（AIC 直接返回） | 探针用例 E **0/30**（真机也是规范写法） |
| **③ 兜底重试** | 回读判定失败则重跑，**上限 8 次并如实打印 attempts** | 见下方实证 |

**契约 §4 明确"原型纯 AIV"**，所以 `AIV_MODE` 不是"绕过 bug"，而是**对纯 AIV kernel 的正确仿真模式**。

### 3.4 裸失败率与重试实证

```
# 同一 binary、同一输入，唯一变量是 SetKernelMode（各 30 次，--retries=1）
  --mode=aiv : 失败  0 / 30
  --mode=mix : 失败 12 / 30        ← 与文档记录的 "1/4 ~ 1/2" 量级相符
```
重试生效（`logs/08_retry_evidence.txt`）：
```
# 第 2 次运行捕获到重试：
[run] launching kernel (attempt 1/8) ...
[run] GM 回读为空（UB 跨进程竞争 / 核未产出）—— retry
[run] launching kernel (attempt 2/8) ...
[run] GM 回读为空（UB 跨进程竞争 / 核未产出）—— retry
[run] launching kernel (attempt 3/8) ...
[run] attempts=3  cores_with_metrics=1/1  V_nontrivial=yes
[verdict] ALL PASS
```

**⚠️ 一个必须说的自曝**：harness 初版把"指标 magic 命中"也算成成功，结果 mix 模式下
**只毁掉 V、指标结构仍完好**，于是失败被当成成功、**重试永不触发**（表现为 `attempts` 恒为 1）。
已改为**只认载荷**（`eigenvectors` 非全零）。正确 kernel 的 V 是正交阵，除 n=0 外不可能全零，
所以这是可靠的成功标志。

---

## 4. 指标口径（哪些是真值，哪些不是）

| 指标 | 来源 | 是否真值 | 说明 |
|---|---|---|---|
| `sweeps` | kernel 计数 | ✅ 真值 | 扫描轮数（含触发收敛判定的那一轮） |
| `rotations` | kernel 计数 | ✅ 真值 | **实际执行**的旋转次数（`apq==0` 跳过的不计，故 ≤ sweeps·n(n−1)/2） |
| `flops` | kernel 逐点累加 | ✅ 真值（计数） | 乘/加各计 1；含旋转参数、A 列更新、Q 累积、排序、MGS |
| `gm_bytes` | kernel 累加 | ✅ 真值（计数） | **逻辑访问字节**，未计 cache line 放大（真机上会更大，故不可直接当带宽模型） |
| `ub_peak` | kernel 计算 | ✅ 真值 | = `InitBuffer` 声明字节数（判 n 能否 UB 全驻的依据） |
| `cpu_wall_ms` | `steady_clock` 包住 `ICPU_RUN_KF` | ⚠️ **非真机性能** | **CPU 仿真墙钟，仅供相对比较**。`tikicpulib` 是功能仿真器，**不提供周期/吞吐计数** |
| `flops_model` | `12·n·rotations` | ✅ 计数 × 契约 §9 公式 | 给 W5 对拍用的口径值 |

**多 batch / 多核聚合口径**：计数类**求和**，`ub_peak` / `norm_A` / `off_norm` 取 **max**（已打印在输出里）。

**没有、也不会有的东西**：任何"仿真 XXX ms ⇒ 真机 XXX ms"的换算。本 harness 只给相对比较。

---

## 5. ★ MGS 消融：harness 能测出"省掉重正交"的后果

契约 §6 判定"末尾 MGS 重正交不可省"。harness 用 `--no-reorth`（编译期开关
`-DCPU_SIM_NO_REORTH=1`，同一份桩 kernel、只差这一个开关）复现了该判定：

| n | 有 MGS：`‖QᵀQ−I‖_F` | 判定 | 无 MGS | 判定 |
|---|---|---|---|---|
| 16 | 5.546221e-07 | ALL PASS | 3.933419e-06 | ALL PASS |
| 32 | 8.451613e-07 | ALL PASS | 2.030124e-05 | ALL PASS |
| 64 | 1.587301e-06 | ALL PASS | 6.596357e-05 | ALL PASS |
| 96 | 2.230970e-06 | ALL PASS | **1.377383e-04** | **FAIL** |
| 100 | 2.399298e-06 | ALL PASS | **1.431093e-04** | **FAIL** |
| 128 | 3.072455e-06 | ALL PASS | **2.185488e-04** | **FAIL** |

**与契约 §6 独立吻合**：契约记的是 "n=64→7.1e-5、n=100→1.4e-4 FAIL"，本 harness 实测
"n=64→6.6e-5、n=100→1.43e-4 FAIL"。有 MGS 时余量约 **30×**。原始存档：`logs/09_mgs_ablation.txt`

---

## 6. 构建脚本与纪律

```bash
bash build_and_run.sh [选项]
  --kernel=stub|official|<path.cpp>   被测 kernel（默认 stub）
  --tiling-dir=<dir>                  tiling 头所在目录（默认 ref_kernel）
  --n= --batch= --uplo=L|U --cores= --tol= --max-sweeps=
  --case=random|blocks|diag|identity  --mode=aiv|mix  --retries= --repeat=
  --no-reorth                         消融实验：关掉 MGS（契约 §6 用）
  --allow-empty                       官方空骨架：接受「无产出」
  --probe[=<name>]                    取证探针（fork / fork2 / where / overlap）
  --build-only  --out=<dir>  --keep-cwd
```

**契约 §7 纪律是结构性保证，不是口头约定**：
* `build_and_run.sh` 把运行目录设在 `/tmp`（构建目录 `OUT`，默认 `/tmp/eigh_cpu_sim_build`）；
* **harness 自己 `chdir("/tmp")`**（可用 `CPU_SIM_RUN_DIR` 指定、`--keep-cwd` 关闭），
  并在配置行打印真实 `cwd`。这样**即使有人在项目树里手跑 `./app_cpu` 也不会污染**
  —— 开发期确实踩过一次（`work/cpu_sim/` 下多出 `cceprint/ npuchk/ stub_reg.log`），
  已删除并加上这道结构性防护。
* 编译期临时文件（如自动生成的实例化包装 TU）也落 `$OUT`（/tmp），不进项目树。

### 纯 g++ 编译官方形态 kernel 需要的两处兼容（**都不改官方文件**）

1. **`GET_TILING_DATA_WITH_STRUCT` 未定义**：官方宏由 ASC 构建期代码生成
   （`tbc/tikcpp/get_op_tiling.py`，把 tiling 字节在编译期烧进数组）。纯 g++ 下不存在
   → `shim/cpu_sim_tiling_shim.h` 给同义兜底（直接 reinterpret `tiling` GM 指针，
   与契约 §3.3 的传参约定一致），仅 `-include` 到 kernel 翻译单元。
2. **`C_DT_FLOAT` / `C_DT_BF16` 未定义**（契约 §3.2 记的就是这件事）：
   **修正一点**：CANN 9.0.0 **自带** `$A/include/ascendc/host_api/tiling/template_argument.h`，
   宏本身可用，只是这两个常量由构建期注入。**补 `-DC_DT_FLOAT=0 -DC_DT_BF16=1` 即可编译，
   无需 shadow 任何 CANN 头**（本 harness 因此零覆盖官方头文件）。
3. **模板入口没有显式实例化**：host 侧只声明模板 → 链接期 `undefined reference`。
   脚本检测源文件是否已含 `template void linalg_eigh`；没有就在 `/tmp` 生成一个包装 TU 补上
   （**不动原件**，官方文件保持原样）。

---

## 7. 替换 W1/W2 kernel 的方法

harness 与被测 kernel 之间**只有两个接口**：① 入口签名；② tiling 头文件（同一份真源）。
所以替换不需要改 harness 一行代码：

```bash
# W1（UB 全驻）
bash work/cpu_sim/build_and_run.sh \
     --kernel=/home/wzh/go/cannjudge/eigh/work/kernel_ub/op_kernel/linalg_eigh.cpp \
     --tiling-dir=/home/wzh/go/cannjudge/eigh/work/kernel_ub/op_kernel \
     --n=8 --case=random

# W2（GM 分块），走 n>128 的分块路径
bash work/cpu_sim/build_and_run.sh \
     --kernel=/home/wzh/go/cannjudge/eigh/work/kernel_block/op_kernel/linalg_eigh.cpp \
     --tiling-dir=/home/wzh/go/cannjudge/eigh/work/kernel_block/op_kernel \
     --n=256 --case=random
```
实测该机制可用：把桩拷到别处再用 `--kernel=<path> --tiling-dir=<dir>` 指向它，输出
`kernel = custom:/tmp/fake_w1/op_kernel/... / [verdict] ALL PASS`。

**W1/W2 需要满足的 4 条**：
1. 入口签名 = 契约 §3.3（`template <typename DT_A> __global__ __aicore__ void linalg_eigh(...)`）；
2. tiling 头文件名 = `linalg_eigh_tiling.h`，且 `length` 在首位（契约 §3.1）；
3. kernel 的数值实现必须含 **MGS 重正交**（§5 已给出反例证据）；
4. （可选）把 `sweeps/rotations/flops/gm_bytes/ub_peak` 写进 `workspace` 的
   `CpuSimMetrics` 槽 —— 见 `cpu_sim_metrics.h` 与桩 kernel 末尾；不写则 harness 只报判据。

**默认 `--mode=aiv`**（对应契约 §4「原型纯 AIV」）。若 kernel 内部自己做了 `g_coreType` 分支，
用 `--mode=mix` 复现并发场景。
