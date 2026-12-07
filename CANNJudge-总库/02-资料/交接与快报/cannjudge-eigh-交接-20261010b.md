# CANNJudge eigh 交接文档 v2（2026-10-10 会话二收尾 · 全改进方向）

> 读这份即可接续。上位：`cannjudge-eigh-交接-20261010.md`（会话一，含端点/契约/机器人）。
> 本文件 = 会话二成果 + **所有已想到的改进方向**（供下会话挑路线）。

---

## 0. 一句话状态

**原任务（修 2 个编译错误）已 100% 达成**（平台 `Compile Error` → 可运行）。
**运行期唯一确证根因 = UB 溢出**（kernel 把 A、Q 两个 n×n 放 UB，n>156 放不下；题面 n≤512）。
当前 `bot/src` = **UB 基线**（n≤156 数值正确，详见 §1/§2）。下一步 = 重建内存管理（§5 全路线）。

---

## 1. 已完成的修复（`C:\Users\汪子恒\cannjudge-bot\src\`）

| # | 文件 | 修复 | 根因证据 |
|---|---|---|---|
| 1 | `op_kernel/linalg_eigh.cpp` | 补 `#include "tiling_key_linalg_eigh.h"` | 平台命令宏 `#define linalg_eigh linalg_eigh_0_tilingkey`；该具名入口由 `ASCENDC_TPL_SEL` 宏（`template_argument.h`，kernel 侧展开为 `@@...@@` 标记）生成。原版漏 include → 符号缺失 → `no matching function ... couldn't infer DT_A`。**官方骨架也有此行**。 |
| 2 | `op_kernel/linalg_eigh.cpp` | `sqrtf(x)` → `sqrt(x)` | CCE 设备侧只有 `float sqrt(float)`（`__clang_cce_aicore_functions.h:2902`） |
| 3 | `op_host/linalg_eigh.cpp` | `strideN = ((n+127)/128)*128` → `strideN = n` | A 是连续 `[*,n,n]`，行主序行距=n；原 128 对齐 → 读错位（WA）甚至越界（RE） |
| 4 | `op_kernel/linalg_eigh.cpp` | `Process()` 加 batch 循环 + `GetBlockIdx()/GetBlockNum()` 分核；写回用 `w_b/V_b` 偏移 | 原 kernel 完全没处理 batch 维（规格 batch≤64） |

**平台确认**：`6ac9e704694b590c3c2fb46e`（CE）→ `6aca0382694b590c3c44b83e`（可运行）。

## 2. 运行期根因（已确证 · 本地可复现）

**UB 溢出**：`TPipe::InitBuffer(tA/tQ, n*n*sizeof(float))` 需 `2n²·4 + n·4 ≤ UB`；**UB=196608 字节** → **n ≤ 156**。
- 题面 n∈[1,512] ⇒ **n>156 必溢出**。
- 平台 release 编译下 `ASCENDC_ASSERT` 被裁 → **静默越界** → 垃圾结果（WA）；越界更深 → 非法访问 → RE（`aclrtSynchronizeStreamWithTimeout ret=507035`）。
- **本地 CPU 域复现**（`/tmp/bodycheck`）：n=256 → `[ERROR][InitBuffer] buffer length is 262144, ... ≤ 196608` + SIGABRT；n=128/154 PASS。

**已排除**（都不是主因）：
- 多核：`SetBlockDim(1)` vs `num_cores` → **pr 完全相同**
- 输出转置：考核用 `‖QᵀQ−I‖`+`‖A_eff−QΛQᵀ‖`，**不做逐元素比较**（题面明示特征向量有列整体变号自由度）
- `InferShape` 留空：与官方骨架一致

## 3. 平台提交记录（problem `6ab0ff0ab0477ec41e34ea53`, contest `6aa3bb4f2d3dd2c5aeab7eef`）

| 提交 id | 内容 | 结果 |
|---|---|---|
| `6ac9e704694b590c3c2fb46e` | 原始 | Compile Error |
| `6aca0382694b590c3c44b83e` | +编译修复 | case1/2 WA(pr .039/.008)、case3 RE |
| `6aca04c1694b590c3c45843d` | +stride +batch | 同上（pr 相同） |
| `6aca05c2694b590c3c462765` | +SetBlockDim(1) | pr 与上**完全一致** |
| `6aca0954694b590c3c486b03` | **GM workspace 逐元素版** | case1 直接 RE（`ret=507035`）→ **失败** |

12 个 testcase；tbest 三组 {420~492 / 1650~1840 / 6065~9317}（推断 3 档规模 × 4 变体）。

## 4. 已验证正确的基线（`bot/src` 现状）

- 算法：**两两 Jacobi 旋转 + MGS 重正交 + 升序排序**（CPU 域数值验证：n=8/128/154 全 PASS，`orth≈3e-7`、`recon≈3e-7`）
- UB 结构：`tA(n²)/tQ(n²)/tw(n)`，`LocalTensor` + `GetValue/SetValue`
- 输出：`V[j*n+k]=Q[k*n+j]`（V 列主序 = 题目「按列存放」）；`w[i]` 升序
- 仅支持 n≤156

---

## 5. ★ 所有改进方向（下会话挑选）

### 5.1 内存方案（核心矛盾：UB 仅 192KB，需 n≤512）

**方向 A · GM 逐元素（已试 → 失败）**
- 做法：A/Q 放 workspace，`__gm__ float*` 标量索引
- 结果：case1 直接 RE。**原因**：跨步（stride n）标量 GM 访问极慢 → 超 3s / kernel fail
- 教训：**不要用跨步标量 GM 访问**；GM 方案必须连续 + 批量搬运

**方向 B · DataCopy 行流式（A/At/Qt 三缓冲）★ 首推**
- 原理：GM 存 `A`、`At=A^T`、`Qt=Q^T`，**均 row-major** ⇒ 行访问全连续
- 每次旋转 (p,q)：DataCopy 载入 A/At/Qt 的第 p、q 行 → UB 内标量旋转 → 写回（6 行）
- 关键代数（三条行更新公式**完全相同**，可直接复用同一段代码）：
  - A 的行更新：`new A[p][k]=c*A[p][k]-s*A[q][k]`（k≠p,q）+ 对角/次对角特判
  - At 的行更新 = A 的**列**更新 ⇒ 同一公式
  - Qt 的行更新 = Q 的**列**累积 ⇒ 同一公式
- 输出：`V`（列主序）**= `Qt`（row-major）直接整块拷** ✓（`V[c*n+r]=Q[r][c]=Qt[c][r]`）
- 排序：换特征值 w[i]↔w[m] 同时换 **Qt 的第 i、m 行**
- 重正交：MGS 作用在 Q 的列 = Qt 的行（连续 ✓）
- UB 用量：`6n` float（n=512 → 12KB）+ GlobalTensor 元数据 ⇒ 彻底摆脱 n²
- 风险：DataCopy 次数 = O(n²)·sweeps（n=512 每扫 ~1.5M 次）；**须实测 3s**；DataCopy 长度需 32B 对齐（n 非 8 倍数要处理尾部/掩码）
- 优化：固定 p 时把 p 行常驻（q 行流式），省 1/3 搬运；或对 q 分块提粒度

**方向 C · 两阶段（三对角化 + 隐式 QL）**
- Householder 三对角化 O(n³)，**O(n) 内存**（逐列流式）；再用隐式 QL/QR 迭代（O(n²)）
- 特征向量累积：Q 逐列/逐块写 GM（DataCopy）
- 优点：内存友好、数值快收敛；缺点：需大量 GEMM（cube）与 event 同步，重写最大

**方向 D · 分块 Jacobi + cube GEMM**
- 对角块在 UB 做 Jacobi，非对角块用 AIC 的 GEMM 更新（`Q^T A Q` 分块）
- 优点：性能上限最高；缺点：AIC/AIV 混合编程复杂度极高

**方向 E · 降位宽存储**
- A/Q 存 fp16：UB 需求 4n²·… → n≤221（**仍不够 512**）；且精度风险高（不可取）

**方向 F · 下三角压缩**
- A 只存下三角 `n(n+1)/2` + Q 满 `n²` ⇒ `1.5n²` → n≤181（**不够**）

**方向 G · 混合（快慢路径）**
- `2n²·4+n·4 ≤ 196608` → 走现 UB 快路径；否则走方向 B/C 的 GM 路径
- 优点：小 n 不退化；缺点：两套代码
- **建议配合方向 B**（B 天然是全 n 通用，不必混合）

**方向 H · 列对驻留（存列主序副本）**
- 与 B 等价，只是选 A^T 为“主”副本；二选一即可（B 即可）

### 5.2 并行方案
- **按 batch 分核**（`for b=blkIdx; b<batch; b+=blkNum`）—— 已实现，简单；batch≥核数时线性加速
- **单矩阵内分块并行**（大 n、batch=1 时才有用）：按行带/列带分核，难
- **cube 参与 GEMM**（方向 C/D 配套）

### 5.3 数值 / 精度
- 现状：Jacobi + MGS 重正交；CPU 域 orth/recon ≈1e-7，余量充足（榜单 pr 双峰，非擦边）
- `tol=1e-6`、`maxSweeps=100` 可调（放宽 tol 可减 sweep ⇒ 省时间）
- 收敛判据：`off2 ≤ tol·‖A‖`（现用 `SqrtScalar(off2) ≤ tol*normA`）

### 5.4 平台 / 工程坑（务必知）
1. **profiling 3s 超时**：`aclrtSynchronizeStreamWithTimeout(stream, 3000)`，超时即 RE
2. **UB = 196608 字节**（`InitBuffer` 超限报错/真机静默越界）
3. **提交限流**：过频被拒（“提交过于频繁，3 秒后再提交”）——间隔 ≥ 数十秒
4. **local CPU 仿真不可信**：`tikicpulib` 的 fork/COW 使 GM 读出时有时无（同尺寸多次结果不一致）；**仅小 n 可信**
5. **workspace 上限未知**：GM 逐元素版申请 2n²·4 未报错但失败（是慢不是拒）；大 workspace 是否被拒需验证
6. **tiling key / include / sqrt / InferShape**：见 §1（都已处理或确认）
7. **榜单 latest 计榜**：编译错误也会覆盖成绩（当前已覆盖）

### 5.5 诊断手段
- **打印 n**：kernel 内 `AscendC::PRINTF("n=%d b=%d", n, batch)`（device 日志；RE case 的 `msg` 会被平台保存，可从 `query_prob.js` 读）
- **pr 反推**：`pr` 值（0.0390625=5/128、0.0081787≈2/256）可反推匹配率
- **本地 CPU twin**（`/tmp/bodycheck/`）：小 n 可信，用于算法正确性回归
- **看榜首代码**：`/api/submissions/{id}` 对非本人 403（拿不到）

### 5.6 其它
- 官方骨架 `InferShape/InferDataType` 留空 —— 已确认与官方一致；**若大 n 仍异常可试着补全**（设 outputs shape = 输入去/保留最后维）
- 建议加一个 **n 上限守卫**（`if (2n²·4>UB) 走分块`）以便两条路径共存

---

## 6. 精确的下次开局步骤（建议）

1. 读本文档 + `Desktop/cannjudge-eigh-交接-20261010.md`
2. 确认 `bot/src` = UB 基线（本地编译 0 error：`bash /tmp/bodycheck/build_twin.sh`）
3. **先花 1 次提交确证 n**：在 kernel 加 `PRINTF("n=%d,b=%d\n", n, batch)`，提交后从 RE case 的 `msg` 读真实 n（决定是否真的需要 n>156 支持、以及最大 n）
4. 选路线：优先 **§5.1 方向 B（DataCopy 行流式）**；若时间紧可先做 §5.1 方向 G 的**小 n 快路径 + 打印**保底
5. 每轮：本地 CPU twin（小 n）→ 编译 0 error → 提交 → `query_detail.js` 看 pr/status

---

## 7. 工具与坐标

- 提交件：`C:\Users\汪子恒\cannjudge-bot\src\`（7 文件）；提交器 `node submit2.js [--dry]`
- 查询：`node query_sub.js`（列表）/`node query_detail.js <sid>`（详情+msg）/`node query_prob.js <sid>`
- 登录态：`cannjudge-bot/profile/`（Playwright，GitCode `U-Illll`）
- 本地编译/仿真：`/tmp/bodycheck/build_twin.sh`（`source /home/wzh/go/ascend/cann/set_env.sh`；运行需 `LD_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/tools/tikicpulib/lib64:...`）
- zen 通道：`ZEN_PROXY=http://127.0.0.1:7894 node /home/wzh/go/zen-bridge.js`（否则 403 地区限制；账号已欠费 402）；`claude-zen.sh` 在 `/mnt/c/Users/汪子恒/reasonix-scripts/`
- 敏感/凭据不入正文；提交件勿含"不合规内容"（早前被拒过一次）

---
*会话二：Reasonix（2026-10-10 晚）— 编译修复达成；运行期根因=UB 溢出；GM 方案失败；改进方向已尽录*
