# VP-501 · g01-golden-family · golden 算法族判定（SVD vs f32-QR 顺序）

**verdict: INCONCLUSIVE**（J1–J3 完成、证据充分；J4 的签名复现在本地不可实现，无法唯一判定族；不猜）
执行环境：`/home/wzh/go/qwen-pool/venv/bin/python`（numpy 2.5.3 / scipy 1.18.1），零额度、无平台调用。
工作目录：`instances/VP-501/work/`（脚本 + npz + json），证据副本：`instances/VP-501/evidence/`。

---

## 1. J1 数据（`matrices.py`，`matrices_meta.json`，`matrices_stdout.txt`）

`total = n*k*batch` 只有 6 个值 ⇒ shape 反推（**假设**，约束 m<=1024,n<=512,k<=64,batch<=32,m>=n）：

| total | m | n | k | batch | 依据 |
|---|---|---|---|---|---|
| 64 | 32 | 16 | 4 | 1 | 最小自由度 |
| 512 | 64 | 32 | 8 | 2 | 最小自由度 |
| 3072 | 512 | 256 | 4 | 3 | W21 已验证（`reports/W21-RESULTS-20261019.md` 优先4） |
| 45 | 30 | 15 | 3 | 1 | 最小自由度 |
| 300 | 100 | 50 | 3 | 2 | 最小自由度 |
| 2400 | 300 | 200 | 4 | 3 | 最小自由度 |

- A = U·diag(s)·Vᵀ（U/V 随机正交，s = 10^U(−3,0)），B ~ N(0,1)；逐 batch 校验 `cond(A) <= 1e3`（实测 169–989，`matrices_meta.json`）。
- seed ∈ {1, 20261017, 42} × 6 shape = **18 组主集**；seed=7 追加 6 组 + 1 组 3072 敏感性 shape（768×384×4×2）= 7 组 extra，共 25 组。
- 复现：`python3 matrices.py matrices.npz`（1.7 s）。

## 2. J2 候选 golden（`lstsq_impl.py`）

| 候选 | 实现 | 说明 |
|---|---|---|
| G1 | `scipy.linalg.lstsq(lapack_driver='gelss')` f64 → f32 | numpy lstsq 默认族（SVD, gelss） |
| G1d | `np.linalg.lstsq` f64 → f32 | numpy 2.5 实际用 gelsd；与 G1 **逐位相同**（差 1.7e-16） |
| G2 | `lapack_driver='gelsy'` f64 → f32 | f64 QR + 列主元 |
| G3 | numpy f32 朴素 Householder QR（`np.dot`=sdot + saxpy，无补偿） | “纯 f32 顺序” |
| G3L | LAPACK f32 gels 顺序（`sgeqrf`→`sormqr`→`strtrs`） | 真 LAPACK 顺序参照 |
| G1f/G2f | 先把 A,B round 到 f32 再以 f64 跑 gelss/gelsy | 模拟平台 f32 输入 |

> **硬事实（J2 的关键限制）**：G1 ≡ G1d ≡ G2 **在 f32 输出上逐位相同**（f64 层面差 ~1e-16 ≪ f32 ulp）。
> 因此在“f32 输出 + 1e-4 容差”的比较框架下，**f64 SVD 与 f64 QR 不可区分**——J2 能区分的是
> “f64 族 vs f32 无补偿族”，不是 SVD vs QR。

## 3. J3「我们」与匹配统计（`match_table.py` / `match_table.json` / `match_stdout.txt`）

OURS = kernel `v13-mixguard` 的 f32 复刻（sha256 `fb3e64da…`，摘录见 `kernel-excerpt.md`）：
Householder 不单位化 v、`alpha=(a0>=0?-nrm:nrm)`、`beta=2/vtv`、`ss/vtv/w` 全走 `tsum_add`（Knuth TwoSum）、
逐列右到左回代 `xj=X_jj/R_jj; X[:jj]-=R[:jj]*xj`、residuals 用原始 A/B 逐列累加。

**复刻正确性对拍（`selftest.py` / `selftest_stdout.txt`）**：
- `tsum_add` cumsum 实现 vs 逐元素 TwoSum 参考：**200/200 逐位一致**；
- `ours_lstsq`（向量化 cumsum）vs 逐元素 Python 版：m=10,n=6,k=2 与 m=16,n=9,k=3 **逐位一致**（maxdiff=0）；
- 良态小问题 vs G1：max|Δ|=1.5e-7（远小于 1e-4）。

容差：`|ours - cand| <= 1e-4 + 1e-4*|cand|`。主集 18 组逐元素匹配数（`match_stdout.txt` 全表）：

| shape(total) | G1 | G2 | G3 | G3L | 平台对照 |
|---|---|---|---|---|---|
| 64 | 62–63/64 | 同 G1 | 61–63/64 | 59–63/64 | c0/c6 = 63/64 |
| 512 | 464–497/512 | 同 G1 | 458–487/512 | 441–483/512 | c1/c7 = 511/512 |
| 3072 | 2627–2720/3072 | 同 G1 | 2541–2651/3072 | 2329–2463/3072 | c2=3042、c8=3071 |
| 45 | 43–45/45 | 同 G1 | 45/45 | 39–45/45 | c3/c9 = 44/45 |
| 300 | 276–285/300 | 同 G1 | 272–277/300 | 271–276/300 | c4/c10 = 299/300 |
| 2400 | 2085–2159/2400 | 同 G1 | 2053–2096/2400 | 1851–1915/2400 | c5=2399、c11=2399 |

（`match_table.json` 含每组每个失配元素的 `[batch,i,c]` 索引。）

## 4. J4 签名复现：三处失败（这是 INCONCLUSIVE 的直接原因）

平台签名（`reports/W20-RESULTS-20261019.md` §三）：10/12 case **恰好 1 个失配**（= nk-1）；
c2(3072) 无列均衡 2306/3072（766 失配）→ 列均衡 3042/3072（30 失配）；c8(3072, 同 shape) 3071/3072。

### 4.1 `nk-1` 在本地没有特殊性 ⇒ 假设前提被削弱
25 组 28 644 个元素中，nk-1 的失配次数：G1=7、G3=9、G3L=11；而总失配 3 555/4 260/5 803。
nk-1 失配占比 0.2–0.5%，**与均匀期望（1/(n·k)）一致**。失配按解行号 i 的分布也近似均匀
（i>=n-10 占 4.3%，均匀期望 3.9%；i<n/2 占 49.5%）。
⇒ 本地数据下 nk-1 不是“天然最病态方向”，平台“恰好 nk-1”更可能是**末元素的结构性/门禁问题**
（W20 §四机制模型），而不是 golden 族造成的数值分歧。VP-501 假设的第一句前提因此无法在本地成立。

### 4.2 c2 的列均衡签名（766→30）在 CPU 复刻上不可复现
`c2_signature.py` 构造 `A = A_eq·diag(10^U(−3,0))`（cond≈945–985，满足 <=1e3），
对每个候选统计“无均衡/有均衡”失配数：

| 候选 | noeq 失配（3 seed） | eq 失配 | 平台 (766 → 30) |
|---|---|---|---|
| G1/G1d/G2/G1f/G2f | 1, 0, 1 | 0, 0, 1 | 差 2–3 个数量级 |
| G3 | 4, 1, 2 | 6, 2, 2 | 同上（且均衡**变差**） |
| G3L | 2, 2, 1 | 3, 1, 2 | 同上 |

⇒ 列均衡在 CPU f32 复刻上**不改善**（甚至略变差），平台却有 +736 元素的改善。
说明平台真机 kernel 的误差模式（尺度相关）与 CPU numpy f32 复刻不同 ⇒ **不能用 CPU 匹配数反推平台 golden 族**。

### 4.3 失配率量级只在“假设平台 c2 数据 cond≈1e3 且无额外误差放大”时才对齐
cond 扫描（seed=1，3072 组，`precision_table.json`）：

| 数据 | G1 失配率 | G3 | G3L | 平台 c2 无均衡 |
|---|---|---|---|---|
| cond=1e1 | 0/3072 | 0 | 0 | — |
| cond=1e2 | 11/3072 (0.36%) | 23 (0.75%) | 47 (1.5%) | — |
| cond=1e3 | 436/3072 (14.2%) | 562 (18.3%) | 743 (24.2%) | **766/3072 (24.9%)** |

G3L 的 24.2% 与平台 24.9% 量级吻合，G1 的 14.2% 需要假设“真机 kernel 比 CPU 复刻误差大 ~1.7×”。
这是**倾向 H-B 的间接证据（低-中置信度）**，但 4.2 已表明真机与 CPU 误差模式不同，故不能据此定论。

## 5. J5 结论

**无法在 H-A（转 SVD/Jacobi）与 H-B（转朴素 LAPACK 顺序）之间二选一 ⇒ INCONCLUSIVE。**

倾向性（**标注为低-中置信度，不作为结论**）：H-B。理由：
1. G1≡G2（f32 输出逐位相同）⇒ 平台 golden 若是 f64 族，其与 ours 的差异应完全由 ours 的 f32 误差决定；
   本地该误差在 cond=1e3 上只产生 14.2% 失配，而平台 c2 是 24.9%（且列均衡后仍有 30 个），f64 族解释需要额外放大假设。
2. 本地 G3L（f32 LAPACK 顺序）在 cond=1e3 上的失配率 24.2% ≈ 平台 24.9%，无需额外假设。
3. W21 真机 V244（double-float 点积）margin 变差（0.126→0.167、0.613→0.824；1/3 档变好），
   与“golden 在 f32 顺序一侧”一致，与非单调的弱证据。

**可证伪预测（下一轮真机 1 发即可判定，零本地成本）**：
- P1（判 H-B）：把 ours 的点积从 `tsum_add` 换成纯顺序 sdot（去掉补偿，其余不动），
  若 c2 的失配数**下降**（pr 上升）⇒ H-B 成立；若上升 ⇒ H-A。
- P2（判 H-A）：把 ours 整体换成 f64 累加（或 Jacobi SVD），若 c2 失配数下降 ⇒ H-A；上升 ⇒ H-B。
- P3（本地可做，需平台 c2/c8 原始数据）：若拿到 c2 与 c8 的 A/B（或随机种子），
  用本报告 `match_table.py` 直接对每个候选算失配数，即可在零额度下判定（当前只缺数据）。

## 6. 复现命令

```bash
cd /home/wzh/go/verimode3/instances/VP-501/work
P=/home/wzh/go/qwen-pool/venv/bin/python
$P matrices.py matrices.npz                 # J1
$P selftest.py                              # 复刻正确性（tsum/ours 逐位对拍）
$P match_table.py matrices.npz match_table.json --tag=main   # J3
$P analyze.py                               # 失配位置分布
$P precision_experiment.py                  # cond 扫描 + 加/去补偿
$P c2_signature.py                          # c2 列均衡签名尝试
```

## 7. 已知偏差 / 限制
- shape 是反推假设（6 个 total 各取最小自由度，3072 取 W21 已验证值）；已用 3072b（768×384×4×2）做敏感性，
  失配数同量级（G1 509–521、G3 666、G3L 682），结论对 shape 不敏感。
- 平台数据分布未知（c2 列尺度病态、c8 良态；其余 case 可能 cond≪1e3），本地随机数据无法覆盖。
- 真机 kernel 的 f32 行为（sqrt、UB/DMA、可能的融合乘加）与 CPU numpy 复刻存在差异，`c2_signature.py`
  的列均衡结果已直接暴露这一点。
