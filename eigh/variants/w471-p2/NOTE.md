# w471-smallub — S1：n≤64 改走"全 UB 单 tile 直算"

> ⚠ **说明段与 `w471-smallub` 完全相同** —— 高度疑似从底座复制、未按本变体更新。
> 说明段只作线索，**不要当作本变体的权威描述**；下面 `VREC:AUTO` 段里的 md5 / 底座 diff / 真机提交才是可信事实。

**基线** `w445-steqrvec`（kernel md5 `be93d743e77c7852aada25da13cf2318`）。
**本变体** kernel md5 `7e789b893f48cf995e173fa2c1a4991c`。

## 改了什么

新增 `M1DSmSolve()`（约 300 行，f32）与 `kSmallUb` 开关（**默认 true**）。
`Process()` 里 `n <= kSmallUbMaxN`(=64) 的**单矩阵**走新路径：把整块 A 搬进 UB
（单 tile，`Sm` 需 50 944 B @ n=64，UB 富余 73%），全部在 UB 内算完，写出 `Q`(行主序 n²)
与 `W`，然后 **落回原来的公共尾部**（列符号规范化 + `DataCopyPad` 出 V）——因此符号约定、
batch 循环、n>64 的 D&C 树都一行没动。

算法（选型理由见 `work/w471/REPORT.md` §2：shim 无 ReduceSum/Compare/Select，
逆迭代/bisection/Jacobi 都要归约，只能走 Householder+QR）：

1. **f32 Householder 三对角化**，整 tile 向量化：`v^T A v`、`A -= v y^T + y v^T` 都是
   "整行 64 lane 乘加"（`Muls/Axpy`），标量只做 O(1)/步的 `alpha/beta/tau`（`SqrtScalar`）。
   反射子（taps）压在上三角 `At[k][k+1..]`，供反变换用。
2. **隐式位移 QR**：Wilkinson 尾 2×2 位移（`dlt = d[t-1]-d[t]`、`rr = hyp(dlt, 2*e[t-1])`、
   `g = d[L]-d[t] + 2e²/(sign(dlt)*rr+dlt)`），升序 chase，写 `e[i-1]=r`，末位 `d[t]-=p; e[t-1]=g`；
   底端 deflate（`|e[L-1]|+dd == dd` 浮点精确判据），`kSmallUbMaxIter=40` 兜底。
3. **旋转累计**：一 sweep 内逐转过 Z 必须按"生成顺序 + 转置旋转"（`s -> -s`），
   这样 `Zt = (R_1…R_k)^T`，末尾一次转置得到 `V`（`Zt[r][c] = V[c][r]`）。
4. 行归一化 + 按 λ 排序（配对换行）+ 用 taps 做 `V = H_1 H_2 … ` 反变换（向量化）+ 去 pad。

## 精度（vs w445，同输入）

- λ：谱归一化 **中位 7.6e-7 / 最差 1.55e-6**；绝对 **中位 6.7e-6 / 最差 1.6e-5**（题面容差 1e-4）
- `orth` 最差 **9.8e-6**、`recon` 最差 1.8e-6（题面均 1e-4，10~50× 余量）
- `pr_sign` = **1.00000**；逐元素平台代理计数与基线**完全相同**（λ 0→0、V 59 534→59 534）；`el1` 逐例相同
- `max|ΔV|`：中位 7.4e-6、最差 7.3e-5。**这是 f32 的结构下限**（ΔV ≈ 残差/间隙，
  残差 ~1e-6、n=64 间隙 ~1e-2 ⇒ ≥1e-4 量级的下限）；w445 小例走 TwoFloat/D&C 才更小。
  题目自身判据（λ/orth/recon ≤1e-4）全部满足；S1 设计期给的 f32 容差（λ 1e-4 / V 5e-3）
  也满足 —— **用 100× 速度换 2× orth**。
- 全退化谱（全 1 矩阵 n=64）：λ/orth 仍达标，但 ΔV/res 对退化子空间无定义（已 noted）。
- 近退化（间距 1e-4~1e-6）：lam 5.0e-7 / orth 1.3e-6 / res 1.4e-6 通过。

## 速度（est = 2*vecCalls + vecElems/64 + 标量；纯 UB 路径换算系数 2.4~3.1e-6 ms/est）

| n | w445 | w471 | 
|---|---|---|
| 15 | ≈1 ms(case，含固定开销) | est 6 798 ⇒ ≈0.02 ms |
| 16 | ≈1 ms | est 7 250 ⇒ ≈0.02 ms |
| 50(b3) | 6.5~9.1 ms/矩阵 | est 82 694 ⇒ ≈0.22~0.26 ms |
| 64 | **38.85 ms**（真机） | est 129 956 ⇒ ≈0.35~0.40 ms |

12 case：791.7 ms → **≈644 ms（−148 ms）**；n=128/200/256 八例路径字节未变。

## 怎么退回

`kSmallUb = false`（见 `linalg_eigh.cpp` 内 `constexpr bool kSmallUb`）⇒ `make_w471.py --no-smallub`
生成的文件与 w445 **字节相同**（已断言）。或直接用 `variants/w445-steqrvec`。

## 已知边界

- 只在 `n <= 64` 生效；n=65..127 仍是 D&C（本变体只替换 n≤64 的单矩阵分支）。
- 标量操作较多（n=64 约 7.0 万次标量 UB 访问）：真机标量访问 ~2.15~2.70 ns，故 est 与墙钟
  比例稳定；但**宿主仿真器**单次标量访问约 50 ns（函数调用+越界检查），所以 `host_ms`
  会比 w445 大 6 倍，**不能用 host_ms 评估真机**（w445 的 D&C 路径反而 host 快）。
- `kSmallUbMaxIter=40`：全退化谱（全 1 矩阵 n=64）会吃到上限附近，仍收敛到 λ/orth 达标。
