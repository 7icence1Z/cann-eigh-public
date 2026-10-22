# vM1D3 kernel 移植笔记（n≤24：two-float chain_fix 全链）

蓝本：`work/householder/chain_fix.py`（未改动）。目标 kernel：`versions/vM1D3/linalg_eigh.cpp`
（907 行），并已拷贝到 `submit/code/op_kernel/linalg_eigh.cpp`。

## 1. check_build 结果

```
bash submit/check_build.sh   # exit=0
[1] kernel 语法编译   ✅ kernel 语法 OK
[2] host  语法编译   ✅ host  语法 OK
error: 0 条
```
（输出中的大量 warning 全部来自 CANN 头文件 `kernel_log.h` 的 `%lu` 格式，非本工程。）

## 2. 变更位置（`linalg_eigh.cpp`）

| 区域 | 行 | 说明 |
|---|---|---|
| two-float 算子 | 154–290 | `TwoFloat` / two_sum / two_prod / quick_two_sum / add / add_f / sub / neg / mul / mul_f / sqrt / div / div_f / inv / asqrt_f / copysign / abs |
| `M1DDlapy2` | 293 | sqrt(x²+y²) |
| `M1DDlartg` | 300 | LAPACK dlartg（C=\|F\|/d，R=SIGN(d,F)，S=G/R） |
| `M1DDlaev2` | 320 | LAPACK dlaev2（2×2 独立符号） |
| `M1DDlasr` | 373 | dlasr('R','V',直接序) 统一应用旋转 |
| `M1DTridiag` | 404 | chain_fix.tridiag（dlarfg：α=−sign(x₁)‖x‖） |
| `M1DDsteqr` | 468 | chain_fix.dsteqr（QL/QR 分块 + 隐式 shift + dlartg + dlaev2 + dlasr） |
| `M1DSortZ` | 630 | λ 升序 + Z 列同步置换（two-float） |
| `M1DBacktransform` | 650 | dorgtr 式 Householder 回溯 |
| `M1DSolve` | 676 | 统一入口 |
| InitBuffer | 748 | `tM1` 运行时大小（n≤24 需 6n²+10n+16 floats） |
| Process 分流 | 796 | n≤24 走 `M1DSolve`；n>24 走 v8 Jacobi（**未动**） |

旧 `M1Tridiag/M1QlBlock/M1Solve/M1Abs` 已删除。

## 3. 内存划分（n≤24，扁平 `LocalTensor<float>`，two-float 逻辑下标 i ↔ 物理 [2i],[2i+1]）

```
AB = 0            [n²]     A_2f（工作矩阵，原地三对角化）
ZB = n²           [n²]     Z_2f（dsteqr 累积特征向量，初值 I）
VB = 2n²          [n²]     Vh_2f（反射子 v，Vh[k][beg+i]=v[i]，v[0]=1）
DB = 3n²          [n+2]    D[1..n]（对角→特征值，1-based）
EB = DB+(n+2)     [n+2]    E[1..n-1]（次对角，带符号 α）
TB = EB+(n+2)     [n]      tau[k]=β
CB = TB+n         [n+2]    Cs（旋转 c）
SB = CB+(n+2)     [n+2]    Ss（旋转 s）
合计 = 6n²+10n+16 floats ；n=24 → 3712 floats = 14848 B（≪ 188416）
```
n>24 时 `tM1` 仅分配 8 floats（保持原 n>24 UB 预算不变，保护线不动）。
输入 A（float n²）搬入后逐元素 `tf_mk(A.GetValue(...))` 转 two-float（lo=0，f32 网格精确）。
输出 `W`（λ）与 `Q`（V，按列存）各取 two-float 的 **hi** 降精度写回（平台为 f32 输出）。

## 4. 约定关键点（与蓝本逐行对齐）

1. **分块**：`|e|² ≤ eps²|d||d±1| + safmin` ⇒ 块 [L,LEND]，并置 `E[L1-1]=0`。
2. **QL/QR 择向**：`|D[LEND]|<|D[L]|` ⇒ 交换 ⇒ 从对角较小端消去；`LEND>L` 走 QL，否则 QR。
3. **dlartg**：C=|F|/d（≥0），R=SIGN(d,F)，S=G/R。
4. **旋转存储**：QL 存 `-S`（`Ss[I]=-S_`）、QR 存 `+S`。
5. **2×2 块**：直接调 dlaev2（RT1 为大特征值），QL 用 `'B'`、QR 用 `'F'` 的 dlasr。
6. **回溯**：`V[:,col] = H₀H₁…H_{n-3} Z[:,col]`，`out[beg] -= pr; out[i] -= Vh[k][i]*pr`（v[0]=1）。

## 5. 移植中发现并修复的骨架缺陷（7 处，均导致精度/正确性问题）

| # | 位置 | 缺陷 | 影响 |
|---|---|---|---|
| 1 | `tf_two_sum` | Knuth 公式写成 `a-(s-w)`（多减一次） | 加法全错，tridiag 直接爆 NaN |
| 2 | `tf_two_prod` | `SPLIT=8193`（f64 的值） | f32 下分半各 13bit，乘积超 24bit 不精确 |
| 3 | `tf_mul` | 结尾 `r.hi=s.hi+s.lo+u.lo; r.lo=0` | 丢低阶 ⇒ 退化为 f32 |
| 4 | `tf_sqrt` | 先 `sub_f(a,r1.hi)` 再 `sub(resid,r1)`（r1 连减两次） | lo 全错 |
| 5 | `tf_add` | 结尾 `res.lo` 三数相加且不再归一化 | 抵消场景只到 2^-35 |
| 6 | `tf_div` | 单步且 `lo=0` | 除法只到 ~f32 |
| 7 | `M1DDlaev2` | `rt2=(ACMX/RT1)*(ACMN/RT1)-(b/RT1)²`（ACMN、b 多除一次 RT1） | 2×2 块第二特征值错 |
| 8 | QR 分块循环 | 写成 `m=LEND; m>L`（永不执行） | QR 分块查找失效 |
| 9 | `M1DDlartg` | `c=tf_div(tf_mk(tf_abs(f)),d)` 只用 `f.hi`，丢 `f.lo` | **旋转退化到 f32 ⇒ Z 正交性 2^-21 ⇒ 约 20–25% 列反号** |
| 10 | `M1DDlaev2` | ADF/AB 仅用 hi | 同类隐患，一并改为完整幅值 |

其中 #9 是「反号率」的**根因**：修好后 `dot(V_kernel, V_cf53)` 全为 +1，反号 0/189。

## 6. 本地 host 回放验证（用 mock `LocalTensor<float>` + 抽取算法段，与 chain_fix.py/numpy 对比）

12 条随机对称阵轨迹（n∈{8,15,16,24}，f32 量化输入）：

```
max|w_kernel − numpy|      ≈ 1.3e-7 … 6.1e-7   （= f32 输出舍入，w 只回写 hi）
kernel 列范数 − 1 最大      ≈ 5.4e-8
kernel vs chain_fix53 |dot|−1 最大 ≈ 2.7e-8
vs numpy 反号列：  chain_fix53 = 0/189     kernel = 0/189   ★
```
三对角化逐步（Wdiag 每步）与 double 版复刻**逐位一致**；dlartg/dlaev2/dlasy 手工核验与蓝本一致。

two-float 算子实测精度：mul ~2^-47、非抵消 dot/sumsq ~2^-46、add(抵消) ~2^-44、sqrt ~2^-47、
dlartg 旋转 c²+s²−1 ~2^-44、dlasr 保正交 2^-44。

## 7. 遗留 / 注意

- 输出 λ、V 仅取 two-float 的 `hi`（f32），与 golden 的 f32 表示可能有 1–2 ulp 差（≈2–4e-7），
  一般在相对容差内；如需更贴，可改为回写 `round(hi+lo)`（设备端需避免 double）。
- `eps` 阈值当前取 LAPACK 的 `f64 eps/2 = 1.11e-16`（EPS2=1.23e-32）以对齐分块路径；
  改回 `2^-48` 会改变迭代次数（52 vs 45）但**不影响反号**（已验证）。
- n>24 路径（v8 Jacobi）与 UB 保护线**完全未改动**。
- 未提交（未跑 submit.sh / submit3_direct.js）。
