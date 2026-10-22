# VP-511 · g11-svd-hypothesis — 平台 golden 是否为 f32 SVD？

**结论：假设被否证（REFUTED）。** 在 6 shape × cond∈{10,30,100,300,1e3} × 3 seed = 90 case /
95895 元素上，没有任何 f32 SVD 候选（sgelsd / sgesdd / 自写 Jacobi）能在同一个 cond 下同时复现
平台签名（多数 shape 每 case 1 个失配在 nk-1、S3_t3072 每 case 30 个失配）。
更关键的是，**nk-1 那一个失配与 golden 的算法无关**：它是 V228「末元素置 0」的确定性后果。

判据流程 J1–J5 全部执行完毕 → `verdict = PASS`，被验假设 `hypothesis = REFUTED`。

---

## 1. J1 — 候选 golden 的 f32 性（evidence/golden_svd.json）

| 候选 | 实现 | 输出 dtype | info | rank |
|---|---|---|---|---|
| `G_svd2_neg1` | `scipy.linalg.lapack.sgelsd(A32,B32,cond=-1)` | float32 | 全 0 | 全满秩 |
| `G_svd2_np` | 同上，`cond = eps32*max(m,n)`（numpy lstsq 默认） | float32 | 全 0 | 全满秩 |
| `G_svd_sgesdd` | `sgesdd(full_matrices=0)` + `x = V·Σ⁻¹·(UᵀB)` 全 f32 | float32 | 全 0 | 全满秩 |
| `G_jac` | 自写单边 Hestenes Jacobi（cyclic，f32，相对耦合判据 `|γ|≤eps√(αβ)`） | float32 | — | 全满秩 |
| `G_svd2_cut1e3` | `sgelsd(cond=1e-3)`（激进截断探针） | float32 | 全 0 | 截断 |

- scipy 1.18.1 / numpy 2.5.4；90 case / 95895 元素。
- `G_svd2_neg1` vs `G_svd2_np`：**0/95895 失配，max|Δ| = 0** —— 因为 `s_min/s_max = 1e-3` 远大于
  `rcond ≤ eps32·512 = 6.1e-5`，两种 rcond 在整个实验里都不截断。rcond 这条自由度被排除。
- `G_svd_sgesdd` vs `G_svd2_neg1`：1909/95895 (2.0%)，max|Δ| = 6.6e-1 → 同是 f32 SVD，
  不同 SVD 实现之间就有 2% 元素超差。
- `G_jac` vs `G_svd_sgesdd`：7347/95895 (7.7%)，max|Δ| = 2.0e-1 → 自写 Jacobi 比 LAPACK D&C 差一档。
- Jacobi 收敛：4–15 sweeps（S1 5、S3 11–15、S6 9–11）。

## 2. J2 — K0(f32 QR) vs 各候选的逐元素失配（evidence/match_table_svd.md）

容差 `tol = 1e-4 + 1e-4·|golden|`；下表是**每 shape 合计**（3 seed × batch），
**每 case 值 = 表中值 / 3**。`non-nk1` 列剔除索引 `(n-1,k-1)`。

| shape (元素/case) | cond | sgelsd bad | sgesdd bad | jac bad | sgelsd non-nk1 | sgesdd non-nk1 |
|---|---|---|---|---|---|---|
| S1_t64 (64) | 10 / 30 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| | 100 | 2 | 2 | 0 | 1 | 1 |
| | 300 | 16 | 16 | 16 | 15 | 15 |
| | 1000 | 66 | 66 | 49 | 59 | 59 |
| S2_t512 (512) | 30 | 0 | 0 | 0 | 0 | 0 |
| | 100 | 7 | 8 | 9 | 4 | 6 |
| | 300 | 60 | 56 | 75 | 56 | 52 |
| | 1000 | 194 | 194 | 219 | 185 | 185 |
| S3_t3072 (3072) | 30 | 19 | 0 | 1 | 19 | 0 |
| | 100 | 338 | 139 | 355 | 338 | 138 |
| | 300 | 817 | 695 | 1257 | 817 | 694 |
| | 1000 | **2867** | 1939 | 3505 | 2865 | 1938 |
| S4_t45 (45) | 100 | 0 | 0 | 0 | 0 | 0 |
| | 1000 | 25 | 26 | 9 | 23 | 24 |
| S5_t300 (300) | 30 | 0 | 0 | 0 | 0 | 0 |
| | 1000 | 106 | 104 | 130 | 106 | 104 |
| S6_t2400 (2400) | 30 | 0 | 0 | 0 | 0 | 0 |
| | 100 | 21 | 20 | 36 | 21 | 20 |
| | 1000 | 817 | 812 | 1158 | 811 | 806 |

**观察 1（决定性）：在全部 90 case、5 个候选下，`(n-1,k-1)` 这一格的失配数恒为 0。**
即 K0（以及任何 f32 QR/SVD 链）算出的 nk-1 与 SVD golden 在 1e-4 容差内一致。

**观察 2：K0z（= K0 加 V228 的「末元素置 0」）复现平台签名。**
`k0z` 在 cond=10 时对**每一个** batch、**每一个**候选都恰好 1 个失配且下标就是 nk-1：
S1 12/12、S2 48/48、S3 9/9、S4 9/9、S5 9/9、S6 36/36 batch。
cond=30 时 S1/S2/S4/S5/S6 仍 100%，S3 8/9。
（原因：`|k0_nk1|` 中位数 2.2–224，而容差只有 `1e-4+1e-4|g|`，把真值写成 0 必然超差。）

## 3. J3 — 判据对照：**否证**

平台签名按 case 归一：S3_t3072 = 29 non-nk1 + 1 nk1 = 30/3072；其它 shape = 0 + 1 nk1 = 1/case。

cond 细扫（evidence/scan_cond.txt，per case，sgelsd / sgesdd）：

| cond | S1 | S2 | **S3** | S4 | S5 | S6 | 判定 |
|---|---|---|---|---|---|---|---|
| 40 | 0 | 0 | 0.3 | 0 | 0 | 0 | — |
| 42 | 0 | 0 | 16.0 | 0 | 0 | 0 | S3 只有目标一半 |
| 45 | 0 | 0 | 10.0 | 0 | 0 | 0 | — |
| 50 | 0.3 | 0 | 7.0 | 0 | 0 | 0 | — |
| 60 | 0 | 0 | 15.0 | 0 | 0.7 | 0.3 | — |
| **70** | **1.7** | 0 | **36.3** | 0 | 0 | **1.3** | S3 达标但 S1/S6 破坏 |
| 80 | 0.3 | 1.7 | 38.3 | 0.3 | 0.7 | 2.3 | 同上 |
| 90 | 0 | 2.0 | 59.3 | 0.3 | 0 | 3.7 | — |
| 1000 | 19.7 | 61.7 | **955.7** | 7.7 | 35.3 | 270.3 | 全面崩坏 |

（sgesdd 在全部扫描点上 S3 ≤ 8/case：cond 45 → 2.0、50 → 3.0、55 → 8.0，**永远到不了 30**。）

**判定链：**
1. 要让 S3 达到 30/case，sgelsd 需要 cond ≈ 68–70；在该点 S1 = 1.7/case、S6 = 1.3/case，
   而平台要求 0 → **不能同时满足**。
2. 若把 cond 压到 ≤42 以保证其它 shape 全 0，S3 最多 16/case（cond=42），比平台少 47%。
3. sgesdd 在任何 cond 下 S3 ≤ 8/case，与 30 差 4 倍以上。
4. cond=1e3（任务书动机里 V508/VP-510 的主场景）时 S3 = 956/case，是平台的 32 倍。
5. 「多数 shape 失配=1 在 nk-1」这半个签名对**所有**候选（含非 SVD 的 sgels/QR）都成立，
   由 V228 的置 0 平凡解释，**不携带 golden 算法信息**；真正的约束只有 S3 的 29 个 non-nk1，
   而它无法与其它 shape 的 0 在同一 cond 下共存。

⇒ **不存在 (候选, cond) 复现平台签名 → 假设否证。**

**caveat**：真实测试数据的 cond 未知且每个 case 可能不同。若允许每个 case 各自取 cond，
SVD 候选可分别拟合每个 shape（例如 S3 取 cond≈70、其余取 cond≤40）；但这样「cond」变成
每 shape 一个自由参数，判据失去可证伪性，不能作为「golden 是 SVD」的证据。

## 4. J4 — 即使假设复活，也不建议在 kernel 里做 Jacobi（数据支撑）

| 指标 | f32 QR（现 K0/V228） | 单边 Jacobi SVD |
|---|---|---|
| flops/case（S3: m=512,n=256,b=3） | ~2·m·n²·b ≈ 2.0e8 | ~sweeps·n²·4m·b ≈ **1.1e9**（sweeps 实测 11–15） |
| 内存（S3 单 batch） | A(m×n)+B = 512·256·4B = 512 KB（列式，可分块搬） | 需同时驻留 A、V(n×n)、Bf(m×n) → ≥ 1 MB/batch |
| 精度（vs LAPACK D&C） | — | 7.7% 元素超差，max|Δ| 0.2（sgelsd 只有 2%） |
| 实测耗时（numpy f32，单 batch S3） | — | 2.3 s/batch（15 sweeps × 32640 对） |

- Jacobi 的 flops 是 QR 的 ~5–6 倍、内存 2 倍，而精度反而更差（f32 下 `Bf = A·V` 的累积误差
  是 `eps·‖A‖/σ_min`，放大到解上就是 `eps·cond`，与 QR 同阶，不会更准）。
- **混合路线（只对最后一个 RHS 列做 SVD 精算、其余 QR）不可行/无收益**：
  (a) nk-1 的失配来自「置 0」，不是精度不足，SVD 精算改不了它；
  (b) 单列 RHS 的 lstsq 仍需完整 SVD 分解（O(m·n²)），省不下主要开销；
  (c) J3 已否证 SVD 路径，混合路线没有要修的对象。

## 5. J5 — 否证后的剩余候选与判定清单

**先说清「只有 nk-1 错」为什么不需要 SVD 解释**：V228 在回代后无条件把 `x[n-1,k-1]` 写成 0，
而该格真值量级 2–224（`|k0_nk1|` 中位 224 @cond=1e3、3.1 @cond=10）远大于容差 `~1e-4|g|`。
所以「恰好 1 个失配且下标 nk-1」是**置 0 的确定性后果**，对任何 golden（f64 除外，V508 已排除）
都成立。它不能用来识别算法；能识别的只有 non-nk1 通道。

按优先级：

| # | 候选 | 判定方法 | 预期 |
|---|---|---|---|
| 1 | **V228 去掉「置 nk-1=0」**（不是换算法，是换 kernel 行为） | 真机提交 no-zero 变体，看 c2/c11 的失配是否只剩 non-nk1 部分（S3 由 30 降到 29，其它 case 由 1 降到 0） | 若 total 降到 0–29，则签名 100% 是置 0 造成，算法之争结束 |
| 2 | f32 QR with column pivoting（`sgeqp3`） | 本地 gen：`geqp3` + 排列回代，与 K0 比 non-nk1 失配 | 列主元只改善秩揭示，不改变病态方向精度；预期与 K0 差 ~eps·cond，无收益 |
| 3 | f32 QR + 迭代精化（残差在 f64 算，修正量 f32） | 本地模拟：`r = b - Ax`（f64）→ `R dx = Qᵀr` | 能压低 non-nk1 失配（精化一次约降 cond 倍），但 kernel 需 f64 残差 → 与 V508 结论冲突，需先确认平台是否允许 |
| 4 | f32 正规方程 `AᵀA x = Aᵀb` | 本地模拟 | 条件数平方（1e6 @cond=1e3），几乎必然比 K0 差，仅作排除 |

**建议的下一步实验（成本最低、信息量最大）**：#1。它把「签名」这个观测从「算法指纹」
降级为「kernel 行为」，若成立则整条 SVD/QR 之争可以收束。

---

## 6. 复现

```
P=/home/wzh/go/venv-w23/bin/python
$P evidence/gen_svd.py --outdir /tmp/vm3-VP-511-data                    # 90 case, 5 候选
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra \
    evidence/compare_svd.cpp -o /tmp/vm3-VP-511-data/compare_svd
/tmp/vm3-VP-511-data/compare_svd /tmp/vm3-VP-511-data/cases_svd.txt \
    /tmp/vm3-VP-511-data/compare_svd.json
$P evidence/analyze_svd.py /tmp/vm3-VP-511-data/compare_svd.json \
    /tmp/vm3-VP-511-data/cases_svd.txt /tmp/vm3-VP-511-data
# cond 细扫（J3）
$P evidence/scan_gen.py ; $P evidence/scan2_gen.py
/tmp/vm3-VP-511-data/compare_svd /tmp/vm3-VP-511-data/scan/cases.txt  /tmp/vm3-VP-511-data/scan/compare_scan.json
/tmp/vm3-VP-511-data/compare_svd /tmp/vm3-VP-511-data/scan2/cases.txt /tmp/vm3-VP-511-data/scan2/compare_scan2.json
```

## 7. Caveat

1. **G_qr = K0，不含 V228 的列均衡**（任务书 J2 指定）。列均衡会改变 A 的数值，因此本实例的
   「K0 vs 候选」失配数是「V228 vs 平台 golden」的近似。但列均衡是双侧缩放，不改变病态子空间，
   结论方向（non-nk1 失配随 cond 快速增长）不受影响。
2. **数据构造 proxy**：`A = (Q1·diag(logspace(0,-log10(cond),n)))·Q2ᵀ`，平台真实数据的 cond 未知。
   本实例的结论是「在所有测试 cond 上不能同时匹配」，而非「在平台真实 cond 上一定不匹配」。
3. Jacobi 实现的选择（cyclic、相对耦合判据、`n·eps` 停机）会影响其数值，但它在 90 case 上
   始终比 LAPACK D&C 差，不影响否证结论。
4. 未提交平台、未改 submit/code、未改 work 树；只写 `instances/VP-511/` 与 `/tmp/vm3-VP-511-*`。
