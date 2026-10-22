# dstedc → Ascend C kernel 移植方案（v1，2026-10-12 制定）

依据：`submit/code/op_kernel/linalg_eigh.cpp`（907 行，AIV-only）+ `work/dstedc/dstedc_lapack.py`（已验证的 Python 蓝本）
前置结论：**golden = dsyevd**；n≤25 走 dsteqr（已 Pass）；**n≥26 走 dstedc**（本方案目标）

---

## 1. 接入点（唯一分流处）

`linalg_eigh.cpp:796` `if (n <= 24) { M1 系列 } else { v8 Jacobi }`

**改法**：把 n>24 的 v8 Jacobi 分支替换为：
```
if (n <= 24)          → 现有 M1（dsteqr 路径），不动
else if (n <= NMAX_DC) → dstedc 分治路径（本方案新增）
else                  → 保护 return（n=512 超内存，维持现状）
```

**同时必须改**：
- `747` `tM1` 尺寸公式（`(n<=24) ? 6n²+10n+16 : 8`）⇒ 新增 dstedc 的 UB 段布局
- `736` 的守护检查 `if ((2*n*n*4 + n*4) > EIGH_UB_USABLE) return;` —— **该式未计入 tM1**，扩容时一并修正
- 硬编码 24 的栈数组：`TwoFloat v[24]`(428) / `upd[24]`(437) / `out[24]`(653) —— 只在 n≤24 路径用，dstedc 新代码**不要复用它们**

## 2. 可直接复用的资产（无需重写）

| 类别 | 位置 | 内容 |
|---|---|---|
| two-float 算术 | 154–288 | `TwoFloat{hi,lo}`、`tf_two_sum`/`tf_two_prod`(SPLIT=4097)/`tf_add`/`tf_sub`/`tf_mul`/`tf_div`/`tf_sqrt`/`tf_copysign`… 全纯标量、无 workspace |
| UB 访问器 | 283–288 | `tf_get(t,idx)` / `tf_set(t,idx,v)`：two-float 以 [hi,lo] 双 float 铺在 `LocalTensor<float>` |
| LAPACK 翻译 | 293–398 | `M1DDlapy2`(293)、`M1DDlartg`(300)、`M1DDlaev2`(320)、`M1DDlasr`(381，支持 'B'/'F') |
| M1 系列 | 404–669 | `M1DTridiag`(404，=dsytrd 复刻)、`M1DSortZ`(630)、`M1DBacktransform`(650，=dorgtr 复刻) |

**⇒ dstedc 只需新写**：`dlamrg`、`dlaed5`、`dlaed6`、`dlaed4`、`dlaed3`、`dlaed2`、`dlaed1`、`dlaed0`（+ 排序补偿）

## 3. 内存预算（★ 先决条件，决定 n 上限）

- UB 常量：`EIGH_UB_SIZE=196608`、`EIGH_UB_USABLE=188416`（`linalg_eigh_tiling.h:6-7`）
- 现有占用（n≤24 时）：`tA`=n² + `tQ`=n² + `tw`=n + `tM1`=6n²+10n+16（floats）
- **workspace 参数目前完全未使用**（`workspace` 仅出现在 `__global__` 签名 705）

**dstedc 的需求（关键项）**：
| 项 | floats | n=128 | n=64 |
|---|---|---|---|
| Q（本层特征向量） | n² | 16384 | 4096 |
| Q2（dlaed2/3 的工作矩阵） | n² | 16384 | 4096 |
| Z / DLAMBDA / W | 3n | 384 | 192 |
| INDX/INDXP/INDXC/COLTYP | 4n | 512 | 256 |
| 叶子 Z（≤SMLSIZ²=625） | 625 | 625 | 625 |
| **合计（单精度 floats）** | | **≈34289** | **≈9265** |
| **two-float 后（×2）** | | **≈68578** | **≈18530** |
| **字节数** | | **≈274KB** | **≈74KB** |
| **对比 UB 可用 188416B** | | **✗ 超 46%** | ✓ 余量充足 |

**⇒ 旧结论作废（2026-10-12 本棒用户确认目标 12/12）：** n=64 可先全 UB；n=128 与 n=512 及 batch case 必须后续覆盖，采用 GM workspace/分块，不以 UB 限制退出目标。

### 内存方案（推荐 A，分两步）
- **A1（先做，覆盖 n≤64）**：全部走 UB，`tM1` 扩到 `≈16n²+28n` floats。**先打通 n=26~64 并验证**（平台 tc 里 n=64 在 tc4/tc10 候选，n=128 在 tc1/tc7）。
- **A2（随后做，覆盖 n=128/512 与批量 case）**：**启用 `workspace` 参数**（GM，DDR 大容量），把 `Q2`、Q/INDX* 等按切片放 GM；UB 只留当前工作块与标量状态。明确 host/kernel 一致的每核/每 batch scratch 布局并计算容量，所有尺寸仍做边界校验。
  - 注意 GM 访问延迟高 ⇒ 只在"每层合并调用一次"的粒度上访问（不要放进内层循环）

## 4. 递归 → 迭代（Ascend C 无递归）

Python 蓝本 `dlaed0_2` 有两个循环：
1. **切分层**：`while IWORK[SUBPBS] > SMLSIZ` 二分 —— 已是迭代 ✓ 直接翻译
2. **合并层**：`while SUBPBS > 1` 自底向上逐层合并 —— **已是迭代**（不是递归！）✓

**⇒ 好消息：Python 蓝本已经是"迭代式"的（照 LAPACK SUBSPS 循环写的），无需改造。**
**唯一"递归"是 `dstedc_tridiag` 的外层按 sub-problem 分块（M>SMLSIZ 走 dlaed0_2，否则 dsteqr）—— 那也是一个 `while START <= N` 循环 ✓**

**⇒ 移植时直接用状态机 + 嵌套 while（照 `M1DDsteqr` 的风格：注释标注 LAPACK 的 goto 标签）。**

## 5. 移植顺序（按依赖，每步可独立验证）

| 步 | 函数 | 验证方式 |
|---|---|---|
| 1 | `dlamrg`（含 1-based 索引；参数化支持 `(1,1)` 与 `(1,-1)`） | 单函数对拍 Python 版；覆盖空段、方向组合与相等值稳定性 |
| 2 | `dlaed5`（2×2 世俗方程） | 单点对照 |
| 3 | `dlaed6`（3-pole 求根） | 单点对照 |
| 4 | `dlaed4`（求根主循环，**含 MAXIT=300**） | Python 版对同一输入比 |
| 5 | `dlaed3`（世俗更新 + 向量合成） | 同上 |
| 6 | `dlaed2`（deflation + dlamrg + 排序） | 同上 |
| 7 | `dlaed1`（合并） | 同上 |
| 8 | `dlaed0`（切分 + 自底向上合并 + 排序补偿） | n=26 单层 → n=128 |
| 9 | 接入 `M1DSolve` 分支 + tM1 扩容 | 本地 CPU 仿真 |

**验证判据**：单函数/单层对拍先通过；随后 `proto/sim/run_sim.sh <n> <batch> <uplo> <cores=1>` 覆盖 n=26/64/128/512 及批量规模，核对符号、特征值与 workspace 边界。CPU 仿真 GM 可信性须按 §12 注意事项评估；最终仍需平台判分确认。

## 6. 必须照抄的两个非显然修复（否则必错）

1. **叶子排序补偿**：`chain_fix.dsteqr` 输出 λ **未排序**（值正确）。
   ⇒ kernel 里 `M1DDsteqr` 之后、进 `dlaed0` 之前，**必须按 λ 升序重排 D 并同步重排 Z 的列**。
   （现有 `M1DSortZ`(630) 已经是干这个的 —— 确认其语义一致后复用）
2. **`dlaed4` 迭代上限 MAXIT = 300**（**LAPACK 是 30**）：
   ⇒ 实测我方世俗方程收敛慢 ~10 倍，30 次不够（INFO=1 达 3.9~8.7%，λ 误差 3e-03）。
   ⇒ kernel 里用 300（性能代价：只在未收敛时才消耗，可接受）。

## 7. 残留风险

| 风险 | 现状 | 缓解 |
|---|---|---|
| 列符号残差 0.04%(n=128)~1.7%(n=512) | dlaed4 步长/初值仍与 LAPACK 有收敛速度差 | ① kernel 里 MAXIT 可再放大 ② 未收敛时二分精修；n=512 仍属于 12/12 目标，须覆盖并实测 |
| GM workspace 延迟 | 未实测 | A1 先全 UB 打通 n≤64；A2 再引 GM |
| two-float 下世俗方程迭代 | 已验证符号 0 反号（bits=48） | — |
| 编译/UB 越界 | — | 每步都用 `check_build.sh` + 仿真守护 |

## 8. 建议排期（预赛截止 2026-11-06，剩 ~25 天）

- **D1–D2**：步 1–4（dlamrg/dlaed5/dlaed6/dlaed4），单点验证
- **D3–D5**：步 5–7（dlaed3/dlaed2/dlaed1），n=26 单层打通
- **D6–D9**：步 8–9（dlaed0 + 接入 + tM1 扩容），**A1 目标 n≤64 全绿**
- **D10+**：A2 引 GM workspace/分块，目标覆盖 n=128、n=512 与所有批量 testcase，按 12/12 判据逐段闭环
- **D17+**：提交验证 + 性能调优（MAXIT 与性能权衡）+ 若无望则保 4/12 转性能
