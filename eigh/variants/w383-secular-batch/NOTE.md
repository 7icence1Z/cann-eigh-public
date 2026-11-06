# W383 · LAED4 世俗方程 Newton 步向量化（batching 探针）

**一句话**：把 `M1DDlaed4` 里每个 Newton 迭代的 `DELTAB[j] -= eta`（4n 次标量张量访问）
改成在 **planar(hi/lo) 镜像**上做向量 op，**逐位不变**，`laed4/secular` 标量访问
n=256 从 8 330 228 降到 4 361 924（−47.6 %），按 34 ns/scalar 预测 **−135 ms**。

## 一、改了什么（`work/w383/mk_w383.py` 可复现，+222 / −100 行）

| # | 变更 | 说明 |
|---|---|---|
| 1 | 新增 `struct DeltaV` | `DELTAB` 的 planar hi/lo 镜像 + 极点 `D[j]` 的 planar 快照 + 10 个 64 元素 chunk 暂存；`ub==nullptr` 时**自动退回**原 interleaved 标量路径（n≤50 UB 路径、`gtile==nullptr` 时的 GM 路径） |
| 2 | 新增 `M1DDvSubConst` | `dst = tf_sub(src, c)` 的向量实现，**逐条复刻** `tf_add(a,-c)`：hi 平面 2sum + lo 平面 2sum + `quick_two_sum` 尾部；64 元素 chunk，约 22 条向量指令 |
| 3 | 4 处 `for j: DELTAB[j] -= eta` | → `dvUpdate(dv, n, eta)` |
| 4 | 5 处 `DELTAB[j] = (D[j]-d1)-d2` | → `dvInit(...)`（极点取 planar 快照 `dv.dHi/dLо`，两级向量减） |
| 5 | ~70 处 `tf_get/tf_set(t, DELTAB+j)` | → `dv.get(j)` / `dv.set(j, v)`（同一批值，只是布局从 interleaved 变 planar） |

**求和循环刻意保持标量**（`psi/dpsi/phi/erretm` 仍逐元素累加），所以
**求和顺序完全没动**，收敛得到的 `tau` 与 w372 逐位相同 —— 这是能保证 0.00 % 的原因。

**scratch 不新增 TBuf / 不新增 DMA**：镜像与暂存从 `gtile`(=tQbV, `qbFloats`) 里
`4k+2n+72` 起切一段（在世俗缓存 `0..6k+5` 与 laed6 scratch 之后、GEMM 面板之前），
入口 UB 预算守卫 `(...)>EIGH_UB_USABLE` 不变。运行时用 `gtile->GetSize()` 复核，
不满足就退回标量路径。

## 二、正确性（判据 = `run.py` 的 `RTOL=ATOL=5e-3`，逐元素、**不翻列号**）

27 个 config（8 个必测点 + clustered / repeat / diagdom / hilbert / tiny / uplo=1）
对 `scipy.linalg.eigh(driver='evd')` float64 参考：

- 必测 8 点：w372 **0.00 % / 0.00 %**，w383 **0.00 % / 0.00 %**
- `clustered 256/200`、`repeat 256/128`、`hilbert 128/200/256`：w372 本来就不是 0.00 %
  （`repeat`/`hilbert` 的逐元素比较本身是病态的：重特征值的特征子空间不唯一、
  Hilbert 在 f32 下已数值奇异），w383 与 w372 **完全相同**
- **全部 27 个 config：`max|ΔV| = 0`、`max|ΔW| = 0`、`#Vdiff = 0`**（逐位相同，
  不只是 0.00 %）

`presubmit.py --expect=12 --expect-plat=8` → devcheck PASS / suite PASS
(题面 12/12、平台代理 8/12) / guard PASS。

## 三、标量账（hostsim，`work/w383/instr383.py`，34 ns/scalar）

| n | laed4 w372 | laed4 w383 | Δ | 预测 Δt | 全核 w372 → w383 |
|---|---:|---:|---:|---:|---|
| 64 | 513 312 | 275 104 | −46.4 % | −8 ms | 1 146 183 → 908 487 |
| 128 | 2 260 200 | 1 189 736 | −47.4 % | −36 ms | 4 003 677 → 2 934 749 |
| 200 | 5 175 816 | 2 704 564 | −47.7 % | −84 ms | 9 824 307 → 7 355 427 |
| 256 | 8 330 228 | 4 361 924 | −47.6 % | **−135 ms** | 14 594 855 → 10 630 599 |

n=256 另加 26.97 M 向量元素 / 480 612 条向量指令（w372 的 laed4 本来是 0 条）。

## 四、没解决 / 待真机

1. **本地墙钟不动**（n=256 151→147 ms）：hostsim 把"向量一条"和"标量一次"都按
   C 循环 1 拍/元素计，本就不模拟 34 ns 的标量访问代价 ⇒ **加速比是模型预测，不是本地实测**。
2. 剩下一半（4.36 M，~148 ms）全在求和循环；再向量化必须做水平归约，**会改变求和顺序**，
   与"逐位不变"不可兼得。
3. `Add/Sub/Duplicate` + `S_V/V_S` 在本地是空实现，**须一次真机冒烟**。
4. 481 k 条向量指令的真实 issue 代价未建模（估计个位数 ms 量级）。
5. 平台数据族未知；本地的 0.00 % 只覆盖随机族。

## 五、提交包

- `work/w383/w383-secular-batch.zip`（37 640 B）4 文件，**已 strip 注释后再编译验证**
- SHA256 `E7A7613FA45B4EF9105E53191AE7B9FC1611047BDCC486DC82C4DDC369B90A8A`
- `linalg_eigh.cpp` SHA256 `6F8AD02801E116E282E46A35FB36ABA6617C5B0F654AF5A441C5235AD3EC7A0E`
- 与 w372 的 kernel 差异：+222 / −100 行
