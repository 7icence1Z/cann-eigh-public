# W392 · 只换求和次序：laed4 八个 secular 求和循环向量化（w388 之上）

**一句话**：基座 `w388-stack`，把 `M1DDlaed4` / `M1DDlaed4EvalILess` 里八个求和循环
（`psi/dpsi/phi/dphi/erretm`）改成 64 lane 分块、按 lane 逐元素用**同一份标量 TwoFloat
表达式**（同 op 序 ⇒ 每 lane 逐位相同）求值，chunk 间按 lane 累加，最后用**补偿式**六级树
归约。项结构（`t=z/DELTAB[j]`、`psi+=z*t`、`err+=` 前缀和）**一字未改**。

## 一、相对 w388 的改动（`+713 −61` 行）

| 项 | 内容 |
|---|---|
| 新常量 | `kSecChunk=64`（lane）、`kSecPlanes=38`、`kSecMinLen=16`（短区间保标量） |
| 瓦片 | `4*SP+14*kDvChunk` → **`6*SP + 38*64`** float；`SP=((n+9)/8)*8` |
| 布局 | `hi[0,SP) lo[SP,2SP) pole.hi[2SP,3SP) pole.lo[3SP,4SP) planes[4SP,4SP+2432) zHi/zLo[+2432,+2432+2SP)` |
| 累加器 | `aPH/aPL/aDSH/aDSL/aEH/aEL = tmp+30..35*64`；`wt=36*64`、`lid=37*64`；归约临时复用 `tmp+0..3*64` |
| 每 lane 代码 | `work/w392/gen_secvec.py` 由标量 DAG 生成：`M1DDsecChunk3` 296 条 / 30 平面、`M1DDsecChunk1` 152 条 / 24 平面 |
| z 镜像 | `M1DDsecZMirror` 每列一次（实测 1.8 存取/元素），把这列的 `z` 摊成 hi/lo 平面 |
| `err` | 前缀和 → 加权点积：升序 `Σ_{l≤m} psi_l = Σ_l (m-l+1)a_l`（weight = `m+1−j0−lane`），降序 weight = `j0−iip1+1+lane`；`err` 保持 `|E_low| + E_high` 形状 |
| 归约 | 六级**补偿式**树（`two_sum` + lo 归并 + `quick_two_sum`，13 条/级）；见 §四 |
| 守卫 | 入口 `6*SP+2432` 计入 `secFloats`；运行期 `6*sp+2432 <= gsec->GetSize()` + 头部余量闸；不满足 ⇒ `dv.ub=nullptr` ⇒ 原标量路径逐字节回退 |

## 二、正确性

- `run.py --suite`：**12/12 题面 + 代理 8/12**，strip 后的 4 文件包重跑同样。
- `presubmit.py --expect=12 --expect-plat=8`：devcheck / suite / guard **全 PASS**。
- `harness.py --bitcmp`（27 config，w388 vs w392）：**27/27 每格百分比完全相同**（8 必需点全 0.00 %）；
  λ **逐位相同**（`#Vdiff(λ)=0`），V 元素级最大差 2.6e-07（1.23 M 元素中 25 271 个不同末位）。
- 单元测试 `work/w392/test_chunk.cpp`：每 lane **0 mismatch**；`psi/dpsi/err` 相对差 1e-15…1e-14。

## 三、计数（hostsim，blocks=1，`UB+GM get/set`）

| n | 全核标量 w388→w392 | laed4 桶 w388→w392 | 桶内向量指令 |
|---|---|---|---|
| 64 | 652 185 → **447 177** | 275 104 → **70 096** | 39 578 → 1 175 288 |
| 128 | 2 111 575 → **1 286 637** | 1 189 736 → **364 798** | 132 198 → 8 011 848 |
| 200 | 5 339 110 → **3 126 027** | 2 704 564 → **491 481** | 335 104 → 7 619 594 |
| 256 | 7 219 233 → **3 689 065** | 4 361 924 → **831 756** | 480 612 → 12 592 302 |

n=256 桶内标量 831 756 = z 镜像 468 532 + `Sum3` 114 126 + `Sum1` 3 058 + laed4 其余 246 040。
向量指令/次：`Sum3` 468（296 体 + ~172 归约/调用）、`Sum1` 198（152 体 + 46）。非 laed4 向量指令
两版本完全相同（3 346 234 / 103 105 / 310 901 / 513 169）⇒ 改动确实只在 laed4 桶内。

## 四、踩到的坑（两个，都已修）

1. **归约必须补偿**。第一版归约每级是 `Add(hi)/Add(lo)`，每级丢 ~0.1 ulp：`phi` 相对差
   2.5e-08 ⇒ Newton 判据 `|w| ≤ eps*erretm` 被顶到边缘 ⇒ `EvalILess` 调用数
   9 980 → **80 337**（8 倍），且部分列整列反号（残差 8.7e-07、`|<vref,v>|=1.000000`），
   必需点 5/8 破（n=256 3.03 %）。改补偿树后误差回 1e-15，调用数与 w388 完全一致。
2. 补偿树里 `Muls(m[ph], m[t0], …)` 写回了**未归一化**的 `s`，而 `lo` 是 `q=s+t` 的伴随项
   ⇒ 每级错半个 ulp。必须写回 `q`。

## 五、包

`work/w392/w392-secular-vec.zip`，40 689 B，4 文件，SHA256
`181EB28BA1AC46AF4371719D48373E98F37A0C6E97C1A5EE390060618E7F4729`；
包内 `linalg_eigh.cpp`（去注释 257 984 chars）SHA256
`F91202597C2B9A368F0AECFFF7BC51128A2BB44EA9B0ECD76E0958490373623E`。

## 六、待真机

`Add/Sub/Mul/Div/Muls/Duplicate` 在 hostsim 是 f32 逐元素替身；真机向量单元若中间精度不同，
每 lane 的逐位性会破（算法与项结构不变，误差量级不变）。`Div` 是本变体新引入的向量原语
（AscendC 标准），此前无变体用过；`EVENT_ID7` 的 S_V/V_S 用法沿用 w388。
