# 评审任务书：LAPACK DSTEDC 复刻 — dlaed1/dlaed2 的 DLAMBDA/INDXQ 语义 bug 定位

## 背景（一句话）
在复刻 LAPACK `DSTEDC`（分治对称三对角特征分解，用于匹配 `numpy.linalg.eigh` 的逐列符号轨迹）
时，**合并层 `dlaed1`→`dlaed2` 的排序/排列逻辑有 bug**，导致特征值错误、深层递归除零。

## 已坐实的硬事实（勿再质疑）
- golden = `numpy.linalg.eigh` = LAPACK **`dsyevd`**：n≤25 走 `dsytrd+dsteqr+dorgtr`，**n≥26 走 `dsytrd+dstedc+dorgtr`**
  （scipy 三档 driver 对照：`evd` 全程 0 反号、`evr`(MRRR) 从 n=16 起不一致、`ev` 在 n=25 为 0 而 n=26 立变 47%）
- 我方 `dsteqr`（叶子）复刻**已 100% 正确**（与 `scipy.eigh(driver='ev')` 全程 0 反号）
- 自研 `tridiag` + LAPACK `stevd` + 自研回溯 = **0 反号** ⇒ **除 dstedc 本身外全链正确**
- 解释器：`/home/wzh/go/cannjudge/pyvenv/bin/python`（numpy 2.5.3 + scipy 1.18.1）

## 症状（实测）
自研 `dstedc_lapack.py`（Python 逐行翻译 Reference-LAPACK，1-based 数组 + R() 舍入包装）：
| n | 结果 |
|---|---|
| 26 / 32 / 50 | `dlaed0_2(d,e)` 的 w 与 `scipy.eigh_tridiagonal(d,e,'stevd')` 差 `max|Δw|=16.5`，**且 w 非单调** |
| 64 / 100 | **CRASH**：`dlaed3` 中 `DLAMBDA[I]-DLAMBDA[J]` 除零（DLAMBDA 有精确重根） |

**根因链**：`dlaed4` 大量 **INFO=1（未收敛）21/26** → `dlaed3` 输出 D 出现重复 → 上层 `DLAMBDA` 重根 → 除零。
在 bits=53（R=恒等，精确 f64）下即发生 ⇒ **纯翻译 bug，非精度问题**。

## 已逐行核对排除（勿重复）
`dlamrg` 翻译、`SIGN(ONE,ETA1)`、`MAXIT=30`、`DLAMCH('E')`(已修为 2⁻⁵²)、
`dlaed6 INFO≠0 → GO TO 250`(翻译的 return 正确)。

## 当前最强嫌疑（请验证或推翻）
`dlaed2` 的这段（翻译）：
```python
for i in range(N1P1, N + 1):
    INDXQ[i] = INDXQ[i] + N1          # 只对位置 I > N1 加 N1
DLAMBDA = [0.0]*(N+2)
for i in range(1, N + 1):
    DLAMBDA[i] = D[INDXQ[i]]          # 用 INDXQ 把 D 重排成"分块形式"
INDXC = dlamrg(N1, N2, DLAMBDA, 1, 1) # dtrd1=1, dtrd2=1
INDX[i] = INDXQ[INDXC[i]]
```
对应 LAPACK `dlaed2.f` 原文（逐行一致）：
```fortran
      DO 10 I = N1P1, N
         INDXQ( I ) = INDXQ( I ) + N1
   10 CONTINUE
      DO 30 I = 1, N
         DLAMBDA( I ) = D( INDXQ( I ) )
   30 CONTINUE
      CALL DLAMRG( N1, N2, DLAMBDA, 1, 1, INDXC )
      DO 40 I = 1, N
         INDX( I ) = INDXQ( INDXC( I ) )
   40 CONTINUE
```
**矛盾点**：`INDXQ` 来自**上一层** `dlaed1` 末尾的
`INDXQ = dlamrg(N1=K, N2=N-K, D, dtrd1=1, dtrd2=-1)`。
`dlamrg` 输出的是**排序位置索引**——其前 K 个**可能含有 > N1 的值**（即来自后半段的元素）。
但 `dlaed2` 的 `+= N1` 只按**位置 I > N1** 加，假设"前 N1 个索引值都 ≤ N1"。
**该假设是否成立？若不成立，正确的 `+= N1` / `DLAMBDA` 构造应是什么？**

另：`dlaed1` 末尾 `dlamrg(..., 1, -1)` 要求**第 2 段（D(K+1:N)，deflated 特征值）降序**；
而 `dlaed2` 输出的 `Z(K+1:N)` 按 `INDX` 升序遍历赋值 ⇒ 看似升序。**这两者如何自洽？**
（`dlaed2.f` 注释 L474-479 称 "first K slots of DLAMBDA" 为未 deflate 的特征值）

## 请回答（务必可执行，≤1500 字）
1. **上述"矛盾点"是否成立**？若成立，给出 `+= N1` / `DLAMBDA` / `INDX` 的**正确语义**与修正代码。
2. 若"矛盾点"不成立（即 LAPACK 的假设确实成立），**证明**它为何成立（用 interlacing 或 dlamrg 的输出性质）。
3. **`dlaed4` 的 `DLAMBDA` 前提是否为"全局升序"**？LAPACK `dlaed4.f` 文档写 "D ... sorted in ascending order"，
   但 `dlaed2` 输出的 `DLAMBDA(1:K)` 是"分块拼接"形式。这两者如何不冲突？
4. **最快的定位手段**：在无 LAPACK 源码可执行（scipy flapack 不暴露 dstedc/dlaed4）的前提下，
   如何用 numpy/scipy 构造**单层合并（n=26，13+13）**的可验证参照，以二分定位 `dlaed1` 内部 bug？
5. 若判定"逐行翻译不可救"，**是否应改用结构化重写**（用 numpy 向量化 + 显式递归代替 GOTO）？
   给出 n≤64 的最小可行结构化实现骨架。

## 纪律
- 单变量 · 零额度本地验证 · 输出简体中文 · 给可执行代码
