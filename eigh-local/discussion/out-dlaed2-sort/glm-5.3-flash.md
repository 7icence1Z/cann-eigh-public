# 结论先行（对应所有问题）

## 1. 你所谓“矛盾点”**不成立** —— 根因是给 `INDXQ` 喂错了值

你把**两种不同的 `INDXQ` 语义**混为一谈了，这正是 bug 本体。

- **`dlaed2/dlaed1` 入口的 `INDXQ`**（来自 `dlaed0` 的 `IQ`）语义是：**“每个位置 j 上特征值的、在它所属子问题内的升序名次，块2用 1..N2 的相对值”**。即位置 I≤N1 处存的值 ∈ {1..N1}，位置 I>N1 处存的值 ∈ {1..N2}（相对名次）。**它是两个独立排列的拼接，不是 dlamrg 的全局合并输出。**
  - 因此 `DO I=N1P1,N: INDXQ(I)+=N1`（按**位置**判块）完全正确：恰好把块2的相对名次换算成全局下标 `N1+1..N`。`DLAMBDA(I)=D(INDXQ(I))` 随后把 D 重排成“块1全升序 ∥ 块2全升序”的**分块拼接**形式——这是故意的，见问题3。
- **`dlamrg` 的输出**（合并全局角色的 `INDXC`/`INDX`/出口 `INDXQ`）才是全局排序置换，其中前 K 个可以含 >N1 的值。它只出现在 dlaed2 的**出口**，不作为 dlaed2 的入口。

所以正确语义一览（可直接当修正基准）：

```
入口 INDXQ[j]  = D[j] 在其子块内的名次（块2为 1..N2）
+=  N1 (仅 I>N1) → 绝对下标
DLAMBDA = [D 绝对下标排出的块1升序 ∥ 块2升序]   # 二段各自升序
INDX    = INDXQ[INDXC[i]]                      # DLAMRG 合并后的全局下标
出口 INDXQ = INDX（全局升序置换）
出口 D(1:N) = 全局升序, D(K+1..жидx' 的... 按 DLAMRG 装载见下
```

**验证你的 Python 这里最容易错的一处**：`INDXQ` 必须来自 `dlaed0` 里 `dsteqr` 的 ICOMPQ 通路（子块内名次），而**不是**你以为的“上一层 dlaed1 末尾 dlamrg(1,-1) 的输出”。后者定义（`1,-1`：第1段升序、第2段**降序**→对应出口 D 降序拼接的特征值序）只用于把 deflated 的 K+1..N 存回 Z/D 的写回阶段。dos: 若你确实把 dlamrg 输出喂给了 dlaed2，`+=N1`/`DLAMBDA` 全错——**这就是你症状的来源**（w 非单调 + 对零频频重根进 dlaed3）。

## 2. （已被2覆盖）LAPACK 假设为何成立

不是靠 interlacing，而是靠 **dlaed0 的 IQ 惯例**：IQ 李 = 各子问题 dsteqr 出口的 ICOMPQ 名次数组按子问题块堆叠；dlaed1 取出本层两个子块的 IQ 列直并入 INDXQ。因此“位置 I>N1 ⇒ 值≤N2”是构造保证的，无需任何谱论证。

## 3. `dlaed4` 的 DLAMBDA 前提 —— **不冲突，但要知道“事实上是全局升序”**

`dlaed2` 出口、`dlaed3` 入口的 `DLAMBDA(1:K)` **确实是全局升序**：dlaed2 内部对分块拼接的 DLAMBDA 跑了 `DLAMRG`，然后把合并结果复制回 DLAMBDA 的前 K 项（经 INDX 与重装）。dlaed3 再对其中被 DLAED4 更新的 K 项维护升序（ furnish：`IF( I.NE.INDX(...) ) swap DLAMBDA, COLTYP 交换`）。所以 DLAED4 的假定成立。若你出现 DLAMBDA 重根/非单调，说明**上游就错了**（见问题1），不是 dlaed4 前提问题。

## 4. 最快定位手段（无需可执行 LAPACK）：**单层可复现构造**

n=26, N1=N2=13，利用 Python 侧取一次 **`scipy.linalg.eigh` 真值**来生成“叶子精确解”，避免你的 dstedc 递归污染：

```python
import numpy as np, scipy.linalg as sla
rng = np.random.default_rng(0)
n, n1 = 26, 13
T = np.zeros((n,n)); di = np.arange(n)
T[di,di] = 2.0; T[di[1:],di[:-1]] = T[di[:-1],di[1:]] = -1.0
w, Q = np.linalg.eigh(T)          # 精确叶子解 + 特征向量
# 1) 单层 dlaed1 输入：D = [w1, w2]（两段各自升序），Z = diff(Q[:,n1-1] , Q[:,n1])
D_in = w.copy()                    # 全局本就升序，天然满足" ~/ 每段升序"
Z = Q[:, n1-1] - Q[:, n1]
z_n = np.linalg.norm(Z)
rho_ = 2.0 / z_n**2               # dlaed1 的 rho = 2/||z||^2（Z 未归一时）
# 2) 单层参照：合并后的 D 应 = 上式直接 rank-1 修正矩阵的特征值, 全局升序
T_rank1 = T + rho_ * np.outer(Z, Z)     # 注意 LAPACK 是减号? 用 w - ? 检查对 d 的方向
w_merged_ref = np.linalg.eigvalsh(T_rank1)
# 3) INDXQ 名次参照（供比对你的 dlaed1/dlaed2 出口）
#    用“分列”测试：块1名次 = np.searchsorted(w1, w1) 等
# 4) 断点：在 dlaed2 入口/出口打印 5 个不变量
```

**在 dlaed2 入口/出口断言这些不变量**（二分定位）：
- 入口：`INDXQ[0:n1]` 是 {1..n1} 的排列、`INDXQ[n1:n]` 是 {1..n2} 的排列（否则喂错值 ✅你的 bug）。
- `DLAMBDA` 出口（deflate 后仍保持前 K 非降）与 `INDX` 是全局排列。
- `W`（ eigenvector 的 z 分量）
