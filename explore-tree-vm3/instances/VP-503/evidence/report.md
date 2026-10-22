# VP-503 · g03-lapack-order · LAPACK sgeqrf/sormqr/strsm 朴素顺序复刻 + 补丁草案

**结论先行**：J1–J3 全部完成；J4 判定为「**K1 使 nk-1 误差上升**」（对唯一非循环的参照系 G1/G2），
死因由 2×2 消融给出：**去补偿是主因（nk-1 误差 ×2.6–4.6，超容差元素 ×2.9–7），dlarfg tau/v 形式几乎中性**。
⇒ 假设（去 tsum_add + LAPACK 朴素顺序能让 nk-1 更接近 golden）**被否证**，verdict = `FAIL`。

---

## 0. 参照系（VP-501 golden 候选未就绪的处置）

`instances/VP-501/` 至今没有任何 evidence/result（`find instances/VP-501 -type f` 只有 task-brief/goal-card/logs），
因此本实例按 VP-501 任务书对候选 golden 的**定义**自行复刻三条（写入 `evidence/lapack_order.cpp`）：

| 代号 | 定义 | 实现 |
|---|---|---|
| G1 | f64 SVD lstsq → f32 | one-sided Jacobi（f64），`x = V((Uᵀb)/s)` |
| G2 | f64 Householder QR lstsq → f32 | `Lstsq64Qr`（f64，dot-product 回代） |
| G3 | f32 朴素顺序 QR（非补偿） | `KernelG3`：列主序 `ld=m`、dlarfg beta 式、plain sdot + saxpy |

> 标注：**G3 与 K1 在算法上同源**，所以「K1 对 G3 的误差」是构造性检查（实测逐位相同，见 J1），
> 不能当作「K1 更接近 golden」的证据。真正有判别力的只有 G1/G2（高精度参照）。

6 组 shape 由 platform pr 分母 `total∈{64,512,3072,45,300,2400}` 反推（`total = n*k*batch`）：

| shape | m | n | k | batch | n*k*b | 说明 |
|---|---|---|---|---|---|---|
| S1_t64 | 64 | 4 | 4 | 4 | 64 | |
| S2_t512 | 128 | 16 | 2 | 16 | 512 | |
| S3_t3072 | 512 | 256 | 4 | 3 | 3072 | W21 已知 c2 形状 |
| S4_t45 | 45 | 5 | 3 | 3 | 45 | |
| S5_t300 | 100 | 10 | 10 | 3 | 300 | |
| S6_t2400 | 256 | 20 | 10 | 12 | 2400 | |

数据：f64 生成 `A = Q1·diag(s)·Q2ᵀ`（s 对数均匀，κ=cond），`B` 高斯，再 cast 到 f32；
seed ∈ {1, 20261017, 42, 7}；cond ∈ {1e3, 100, 10}。共 164 个 (shape,seed,batch) 数据集 / 25572 个 solution 元素。

---

## 1. J1 — K0 / K1 两版 f32 实现

* **K0** = 当前 kernel 顺序：`tsum_add` 补偿求和 + 单位化 `v_hat` + `w = 2*(v_hatᵀx)` + 列主序逐列回代。
  与 VP-206 `evidence/replica.cpp::ReplicateKernel` 逐语句对照（去注释/空行、`d.A→A` 归一化后）：
  `evidence/k0_vs_replica_diff.txt` →
  ```
  --- replica.cpp:ReplicateKernel
  +++ lapack_order.cpp:KernelK0
  @@ -1,3 +1,3 @@
  -F32Result ReplicateKernel(const Dump& d) {
  -const uint32_t m = d.m, n = d.n, k = d.k, mp = d.mp;
  -F32Result out;
  +F32Sol KernelK0(const std::vector<float>& A, const std::vector<float>& B,
  +uint32_t m, uint32_t n, uint32_t k, uint32_t mp) {
  +F32Sol out;
  # normalized statement counts: replica=66 k0=66
  ```
  ⇒ 只有签名/类型三行不同，**算术语句序列完全相同**（VP-206 已证明该序列与 CPU-sim dump 逐位一致）。
* **K1** = LAPACK 顺序：`snrm2` 式 plain f32 累加（`ss = Σ_{j+1..m-1} x²`）、
  `beta = -sign(a0)·sqrt(a0²+ss)`、`tau = (beta-a0)/beta`、`v` 不单位化（`v[0]=1` 隐含，`x *= 1/(a0-beta)`）、
  每列 `w = tau·(vᵀcol)` 后 saxpy `col -= v·w`；回代与 K0 **同构**（dtrsv/dtrsm 的 `x_j /= R_jj; x_{<j} -= R_{:,j}·x_j` 形式，
  这一点在 LAPACK `dtrsm(side=L,uplo=U,trans=N)` 与 kernel 的右到左列回代中本就相同，不是本次改动点）。
* 编译：`g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra`（`evidence/build.log` 为空 = 0 warning）。
* **构造性自检**：K1 与独立书写的 G3（列主序 `ld=m`，不同代码路径）在 164 个数据集 × 3 个 cond 上
  `k1_vs_g3_max_rel = 0.000e+00`（逐位相同）⇒ 移植**无实现偏差**。

## 2. J2 — nk-1 相对误差与匹配数（6 组 shape × 4 seed × 3 cond）

匹配判据沿用竞赛容差 `|Δ| ≤ 1e-4 + 1e-4·|golden|`；`margin = |Δ| / tol`（>1 即超容差）。

### cond = 1e3（主实验，`evidence/match_table_cond1e3.md`）

| golden | ver | nk-1 rel mean | rel med | rel max | margin mean | margin max | nk-1 超容差数据集 | 匹配/元素 | 恰好 total-1 的数据集 |
|---|---|---|---|---|---|---|---|---|---|
| G1_svd64 | K0 | 1.003e-04 | 1.239e-05 | 5.899e-03 | 0.772 | 43.85 | 13/164 | 22906/25572 | 27 |
| G1_svd64 | K1 | 4.090e-04 | 3.508e-05 | 4.607e-02 | 2.373 | 192.41 | 47/164 | 18080/25572 | 7 |
| G2_qr64 | K0 / K1 | 与 G1 同列（G1≈G2，见下） | | | | | | | |
| G3_f32naive | K0 | 4.949e-04 | 3.609e-05 | 5.096e-02 | 2.904 | 207.01 | 47/164 | 17743/25572 | 5 |
| G3_f32naive | K1 | 0.000e+00 | 0.000e+00 | 0.000e+00 | 0.000 | 0.00 | 0/164 | 25572/25572 | 0 |

> G1（f64 SVD）与 G2（f64 QR）在本次数据上给出**完全相同的统计**（表内 K0/K1 两行与 G1 一致），
> 说明 nk-1 处的 f32 误差远大于两种 f64 算法之间的差异 —— 高精度参照系是稳健的。

### 逐 shape（cond=1e3，nk-1 rel 中位数 / margin 最大值）

| shape | K0 rel(G1) | K1 rel(G1) | K0 mar(G1) | K1 mar(G1) | K0 mism elems | K1 mism elems |
|---|---|---|---|---|---|---|
| S1_t64 | 1.217e-05 | 3.595e-05 | 2.19 | 4.11 | 26/256 | 66/256 |
| S2_t512 | 1.064e-05 | 2.541e-05 | 0.96 | 7.31 | 139/2048 | 432/2048 |
| S3_t3072 | 2.158e-05 | 7.830e-05 | 18.94 | 15.79 | 1695/12288 | 4070/12288 |
| S4_t45 | 4.098e-05 | 3.130e-05 | 1.95 | 1.68 | 21/180 | 31/180 |
| S5_t300 | 9.581e-06 | 1.773e-05 | 0.46 | 1.12 | 79/1200 | 255/1200 |
| S6_t2400 | 1.351e-05 | 4.781e-05 | 43.85 | 192.41 | 706/9600 | 2638/9600 |

### 条件数敏感性（同一代码，仅换 κ）

| cond | K0 nk-1 rel mean | K1 nk-1 rel mean | K0 margin mean | K1 margin mean | K0 失配元素 | K1 失配元素 |
|---|---|---|---|---|---|---|
| 1e3 | 1.003e-04 | 4.090e-04 | 0.772 | 2.373 | 2666/25572 | 7492/25572 |
| 100 | 5.369e-06 | 1.349e-05 | 0.040 | 0.113 | 101/25572 | 578/25572 |
| 10 | 1.037e-06 | 4.688e-06 | 0.004 | 0.009 | 0/25572 | 0/25572 |

## 3. J3 — 最小移植补丁草案（3 hunks，不动 submit/）

`evidence/diff_draft.patch`（`patch -p1 --dry-run` rc=0，随后实打 rc=0）：

| hunk | kernel 行号（W16-V70-normV `code/op_kernel/linalg_lstsq.cpp`） | 改动 |
|---|---|---|
| ① `@@ -180,32 +180,28 @@` | **182–197**（新 183–198） | `ss` 改普通 f32 累加（去掉 `tsum_add`）、`vtv` 计算消失；`nrm/alpha/v0` → dlarfg `alpha(beta)/tau/scal`；`ubV` 由 `v0·invv` 改为 `v[0]=1, v[i]=x_i·scal`（不单位化）；守卫 `if (vtv>0)` → `if (tau!=0)` |
| ② `@@ -213,11 +209,12 @@` | **216–220** | A 右侧列：`tsum_add(w,wC,…)` + `w=2*(w+wC)` → plain `w += v·col`、`w = tau*w`；saxpy 不变 |
| ③ `@@ -234,11 +231,12 @@` | **237–241** | B 全部列：同 ② |

对角写值（原 253 行 `ubCol.SetValue(j, alpha)`）**无需改动**：新代码仍用变量名 `alpha` 承载 dlarfg 的 beta，
因此补丁保持在 3 处。残差的 `tsum_add`（原 323 行）与残差路径未动（假设只覆盖 `sgeqrf/sormqr/strsm`）。

## 4. J4 — 判定与死因

**判定：K1 使 nk-1 误差上升（对 G1/G2），假设被否证。**

* K1 在 nk-1 上更好（margin 更小）的数据集比例：**44/164（cond=1e3）、21/164（cond=100）、41/164（cond=10）**
  → 27% / 13% / 25%，**低于抛硬币**；平均 rel 误差 2.5–4.5×。
* 全体元素失配数同时变差 **2.8×（1e3）/ 5.7×（100）**（K0 2666→K1 7492；101→578）。
* 唯一「K1 误差 = 0」的参照是 G3 —— 那是 K1 的同构孪生（逐位相同），循环论证，不构成证据。

**死因（2×2 消融，`evidence/ablation_cond1e3.md`，均对 G1）**

| variant | 改动 | nk-1 rel mean | margin mean | nk-1 超容差 | 失配元素 |
|---|---|---|---|---|---|
| K0_comp_vhat | 基线（当前 kernel） | 1.003e-04 | 0.772 | 13/164 | 2666/25572 |
| V1_plain_vhat | **只去补偿** | 3.810e-04 | 2.372 | 40/164 | 7644/25572 |
| V2_comp_tau | **只换 dlarfg tau/v 形式** | 1.012e-04 | 0.814 | 18/164 | 2827/25572 |
| K1_plain_tau | 两者都改 | 4.090e-04 | 2.373 | 47/164 | 7492/25572 |

* **去补偿是主因**：rel ×3.8（1e3）/ ×2.6（100）/ ×4.6（10），失配元素 ×2.9（1e3）/ ×7.0（100）。
* **dlarfg 的 tau/v 形式几乎中性**：rel +0.9%，margin +5%，失配 +6%（cond=100 时甚至略优：90 vs 101 失配）。
* 组合（K1）≈ 去补偿单因素，说明两个因素不叠加、主因单一。

**为什么「W21 的 ff 变差」不能支持本假设**：nk-1 处的 margin 由舍入噪声主导（κ²ε 量级），
任何改变运算顺序/精度的扰动都会让它在这个量级上**随机**跳动 —— 本次 V2（精度不变、只换反射子形式）
的 margin max 就从 43.85 跳到 44.91、失配元素 2666→2827，而 K1（精度更差）在 S3 的 margin max 反而
比 K0 小（15.79 vs 18.94）。W21 观察到「加精度 2/3 数据集变差」与噪声一致，不足以推出「golden 更接近纯 f32」。

**留给后续 VP 的旁证（不作为本 VP 的判据）**：平台签名是「每 case 只错 nk-1（8 例 total-1，c2 29/3072）」。
本实验中 K0 对 G1 的失配数（cond=100：101/25572 ≈ 0.4%）与 c2 的 29/3072 ≈ 0.9% 同量级；
而 K0 对 G3（朴素 f32）在 cond=100 已是 663/25572 ≈ 2.6%（cond=1e3 达 30%），
若 golden 真是朴素 f32 顺序，现有 kernel 应当在 c2 上错约 80 个元素而非 29 个。
⇒ 与「golden 是 f64 级参照」更自洽；要过 nk-1 应走**提高末元素精度**（例如末列/末行 ff 点积 + 迭代精化）而非降精度。

## 5. 复现

```bash
cd /tmp/vm3-VP-503-lapack-order
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
    /home/wzh/go/verimode3/instances/VP-503/evidence/lapack_order.cpp -o lapack_order
./lapack_order --out=raw_cond1e3.json  --cond=1e3 1 20261017 42 7     # ~30 s
./lapack_order --out=raw_cond100.json  --cond=100 1 20261017 42 7
./lapack_order --out=raw_cond10.json   --cond=10  1 20261017 42 7
cd /home/wzh/go/verimode3/instances/VP-503/evidence
python3 analyze.py /tmp/vm3-VP-503-lapack-order/raw_cond1e3.json cond1e3
python3 analyze_ablation.py /tmp/vm3-VP-503-lapack-order/raw_cond1e3.json.ablation.json cond1e3
python3 make_patch.py
```
