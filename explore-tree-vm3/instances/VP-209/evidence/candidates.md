# VP-209 · 毒值数值机制候选枚举（零额度）

**结论先行**：在 7 个可命名候选中，只有 **K3 = C[n-1][k-1]（QR 后 RHS 最后一列的最后一个分量）** 满足全部约束；K1/K2/K5/K6/K7 被本地证据 + W16 画像排除，K4 是 K3 的等价描述（无独立自由度）。下一轮最优先实验：**VP-211 在 b3 回代前把 C[n-1][k-1] 强制写 0 并打印其 bits，1 发真机**。

- 复刻工具：`evidence/cand_dump.cpp`（沿用 VP-206 `replica.cpp` 的逐位复刻算术序）
- 内核基线：`/home/wzh/go/cannjudge/lstsq/work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp`（只读）
- 台账：`/home/wzh/go/cannjudge/lstsq/trial-ledger.jsonl`（只读，103 行；本实例零真机提交）

---

## 1. W16 毒值画像（台账实测，J1 的筛选基准）

| 事实 | 证据（台账行） | 数值 |
|---|---|---|
| B1 基线 | L101 `W16-V70-normV` | c0=1.0, c1=0, c2=0.750977, c6=0, c8=0, c11=0.999583 |
| B2 最后元素写 0 | L92 `W15-V61-b3lastzero` | c0=0.984375, c1=0.998047, c2=0.751302, c6=0.984375, c8=0.999674, c11=0.99875 |
| B3 最后元素写 1.0 | L93 `W15-V62-b3lastone` | **与 B2 的 6 个 pr 完全相同** |
| B4 denormal 置 0 | L94 `W15-V63-b3ftz` | 与 B1 相同（c0=1, c1=0, c6=0, c8=0） |
| B5 exp==255 置 0 | L89 `W15-V58-b3bitclean` | 与 B1 相同 |
| B6 \|v\|>1e3 置 0 | L90 `W15-V59-b3clamp1e3` | 与 B1 相同 |
| B7 \|v\|>9e15 / 8.4e6 置 0 | L97 `V66` / L98 `V67` | 与 B1 相同 |

由此得到筛选用的硬约束：

- **F1 毒点唯一**：只替换 b3 解数组的最后 1 个 float。
- **F2 写 0 == 写 1.0**（B2==B3，逐 case 完全相等）⇒ 修复只取决于"不写原毒值"，与替换值无关。
- **F3 替换后其它元素全对**：把 pr 乘以分母 `n·k·batch` 反解，c0/c6 错 4/256，c1 错 3/1536，c8 错 2/6144 ⇒ 残留错误 ≤ batch=4，只可能来自被替换的位置。
- **F4 原值还会破坏 b0–b2**：基线 c1/c6/c8 全 0，而 V42（b3 不写）给 0.75 ⇒ 毒值叠加了写回/越界破坏。
- **F5 毒值是"有限、正常指数、量级 ≤1e3"的 float**：B4–B7 四类清理全部无效。
- **F6 量级随 case 变化**：同代码同 shape，V70 的 c0=1.0 而 c6=0.0；V61 替换后两者同回 0.984375。

---

## 2. 候选清单（J1：公式 + 行号 + 对照画像）

行号均指 `work/W16-V70-normV/code/op_kernel/linalg_lstsq.cpp`。

| ID | 机制 | 公式 | 行号 | 对 F1–F6 的筛选 |
|---|---|---|---|---|
| **K1** | R 对角元 | `alpha = ±sqrt(Σ_{i≥j} v_i²)`；回代分母 `xj=X[n-1]/R[n-1][n-1]` | L191-199, L210, L274 | F1/F2/F5 可过；**F6 不过**：四形状 \|R_nn\| 恒为 1e-2（bits 仅符号差），c0 与 c6 无法区分 ⇒ 排除 |
| **K2** | 回代放大因子 | `1/R[n-1][n-1]` | L274 | 同 K1：恒 ±100 ⇒ **F6 不过** ⇒ 排除 |
| **K3** | C 最后分量 | `w=2·(v̂ᵀBT[:,k-1]); BT[:,k-1]-=v̂·w; C[n-1][k-1]=BT[k-1][n-1]` | L232-252, L266, L274 | **全部通过**：唯一在 QR→回代数据通路上且随 case 变 3.1× 的量；\|C\|≤0.86 正好落在 V58/V59/V63/V66/V67 的盲区 ⇒ **保留（领先）** |
| **K4** | x[n-1] 单步值 | `xj = C[n-1]/R[n-1]`，写入 solution | L274-275, L280-282, L289 | 它就是毒值槽本身；但 `xj = K3/K1` 且 K1 恒 ±0.01 ⇒ **无独立自由度（等价描述）** |
| **K5** | 单步更新残差 | `delta_i = R[i][n-1]·x[n-1]`（i<n-1） | L276-278 | `delta_max/|x|` = 4.8e-10…9.3e-10，比毒值小 9 个数量级，改 0 不可能把 pr 从 0 翻到 1（容差 1e-4）⇒ **排除** |
| **K6** | v̂ 最后分量 | `nv=sqrt(vtv); v̂[n-1]=(a0-α)/nv` | L191-199, L203-208 | 只在 QR 投影中被读（L211-252），回代不读 ubV；V61/V62 替换 solution 不会改变 v̂ ⇒ 无法解释 F2/F3 ⇒ **排除** |
| **K7** | B 最后一行范数 | `‖B[m-1][0:k]‖₂` | L150-172（输入转置） | 输入统计量，不入 x 的数据通路；c0=1.069 与 c6=1.085 几乎相同却 pr 1.0 vs 0.0 ⇒ **F6 不过** ⇒ 排除 |

---

## 3. 本地证据（J2：f32 复刻，c0/c1/c6/c8，batch=4）

形状取自 W14-P0A §四 time 反解 + 启动与 testcase 探测 §五，并用 V61 的 pr 分数交叉验证（c1：1533/1536；c8：6142/6144）：

| case | (m,n,k,batch) | 输入来源 |
|---|---|---|
| c0 | 32,16,4,4 | CPU-sim dump，harness seed=20261017, cond=100 |
| c1 | 192,96,4,4 | CPU-sim dump，seed=20261017 |
| c6 | 32,16,4,4 | CPU-sim dump，seed=20261018（同 shape 不同数据） |
| c8 | 768,384,4,4 | `gen_inputs` ×4（seeds 20261021..24；c8 跳过 CPU-sim 以控时，保真由 c0/c1/c6 承担） |

**复刻保真**（J2 前提）：c0 的 b3 最后元素 = `-76.6981277`，bits `0xc2996571`，与 VP-207 真机前 CPU 仿真实测 `-76.69812774658203 (0xc2996571)` **逐位一致**；c0/c1/c6 的 `x_lastlast_sim == x_lastlast`（与官方 harness sol 逐位相同，见 `sim_c0.log`/`sim_c1.log`/`sim_c6.log`）。

### 3.1 b3 各候选量的数值（`evidence/{c0,c1,c6,c8}.json`）

| case | x[n-1][k-1] | R[n-1][n-1] | 1/R_nn | C[n-1][k-1] | delta_max | v̂[n-1] | ‖B[m-1]‖ |
|---|---|---|---|---|---|---|---|
| c0 | -76.6981277 | -0.00999999978 | -100 | 0.766981244 | 7.14306978e-08 | 0.724115431 | 1.0691148 |
| c1 | -53.5517769 | 0.00999999978 | 100 | -0.535517752 | 2.571627e-08 | -0.768415332 | 0.847174883 |
| c6 | 85.1926804 | 0.0100000007 | 99.9999924 | 0.851926863 | 5.9506398e-08 | -0.772006273 | 1.08460093 |
| c8 | 27.1971359 | 0.00999999978 | 100 | 0.271971345 | 2.01842916e-08 | -0.71078366 | 1.23597217 |

bits：

```
c0: x=0xc2996571  R_nn=0xbc23d70a  C=0x3f4458e2  vhat=0x3f395fa1
c1: x=0xc2563505  R_nn=0x3c23d70a  C=0xbf0917b1  vhat=0xbf44b6de
c6: x=0x42aa62a7  R_nn=0x3c23d70b  C=0x3f5a17e1  vhat=0xbf45a234
c8: x=0x41d993bc  R_nn=0x3c23d70a  C=0x3e8b3fd4  vhat=0xbf35f5eb
```

### 3.2 关键判据（`evidence/summary.txt`）

- **K3 ⇔ 毒值槽**：`x_lastlast / C_lastlast` = `-100.000004, +100.000003, +99.9999931, +100.000005`，与 `1/R_nn` 的相对误差 ≤5e-8 ⇒ `x[n-1] = C[n-1]/R[n-1]` 在四形状上完全成立。
- **K1/K2 无 case 自由度**：`|R_nn|` 恒 1e-2，`|1/R_nn|` 恒 100（range 分别 [−0.01,0.01]、[−100,100]，仅符号变化）。
- **K5 量级不足**：`delta_max/|x_lastlast|` ∈ [4.8e-10, 9.3e-10]。
- **K6 窄幅**：v̂ ∈ [−0.772, −0.711]（1.086×），且不在回代数据通路。
- **K7 弱相关**：Pearson r(‖B[m-1]‖, x_lastlast) = +0.490（n=4，不显著）；c0 与 c6 范数几乎相同（1.069 vs 1.085）但结果相反。
- **K3 量级随 case**：|C| ∈ [0.272, 0.852]（3.13×），与写入值 |x| 的 [27.2, 85.2]（3.13×）同步。

原始汇总：`evidence/summary.txt`；逐形状 JSON：`evidence/c0.json`…`c8.json`；复刻源码：`evidence/cand_dump.cpp`。

---

## 4. 可证伪预测（J3：下一发真机应观察到什么）

| ID | 下一发真机实验（只改 b==batch-1） | 应观察到（可证伪） | 与 W16 事实冲突？ |
|---|---|---|---|
| **K1** | 打印 b3 的 `R[n-1][n-1]` bits；回代前把 R_nn 改为 1.0 | R_nn ≈ `0xbc23d70a/0x3c23d70a`（\|R\|=0.01）在 c0/c6/c8 全相同；改 R_nn 只会把 x 缩放 100×，pr 不恢复 | **冲突**：F6 要求 case 相关；c0（1.0）与 c6（0）的 R_nn 相同 ⇒ 排除 |
| **K2** | 同上，打印 `1/R_nn` bits | 恒 `0xc2c80000/0x42c80000`（±100）；不随 case 变 | **冲突**：F6 ⇒ 排除 |
| **K3** | 回代前打印 `BT[k-1][n-1]` bits，并把它强制写 0.0f | (a) 打印的 \|C\| ∈ [0.2,1.0]、指数正常，符号与本地预测一致；(b) c6/c8 的 pr 从 0 跳到 ≥0.98（只剩最后元素错），c0 从 1.0 掉到 ≈0.984375（同 V61） | **不冲突**：唯一同时满足 F1–F6 的候选 |
| **K4** | 打印 `xj` bits 与 solution 回读 bits | 两者必须相同；若不同 ⇒ 毒值在 ubSol→GM 写回段（F4 分支），K4 作为算术来源被证伪 | 不冲突（但与 K3 不可区分，只提供写回分支判别） |
| **K5** | b3 跳过 `i<n-1` 的更新（delta=0） | pr 不变（最多 1 个元素翻转） | **冲突**：1e-8 相对量无法造成 0→1 的 pr 变化（容差 1e-4）⇒ 排除 |
| **K6** | b3 在 QR 后把 v̂[n-1] 置 0 或 ±1 | 解被大范围破坏（k 列×n 行），pr 崩溃而非恢复 | **冲突**：回代不读 v̂，V61/V62 也无法改变 v̂ ⇒ 排除 |
| **K7** | b3 打印 ‖B[m-1]‖ | c0≈1.069、c6≈1.085（几乎相同），与相反 pr 不相关 | **冲突**：F6 ⇒ 排除 |

**排除计数**：K1、K2、K5、K6、K7 共 5 个（≥2，满足 J3）。

---

## 5. 判读（J5：下一轮最优先候选 + 验证方法）

**最优先：K3（C[n-1][k-1]）**。理由：它是 QR→回代数据通路上唯一具有 case 自由度的量；`x_lastlast/C_lastlast = 1/R_nn`（≤5e-8）已在四形状上证明；且 |C|≤0.86 正好避开 V58/V59/V63/V66/V67 的所有清理（与 F5 的"全部无效"自洽）。

**验证（VP-211，W18 首实例；若 W17 仍有空位则顺延编号）**：

1. 底 `work/W16-V70-normV/code`，只改 `linalg_lstsq.cpp`；
2. 在 b3（`b+1==mBatch`）的 QR 结束、回代开始之间：`PRINTF` 打印 `BT[k-1][n-1]` 的 bits；随后把该位置 `SetValue(..., 0.0f)` 并 `DataCopyPad` 回 workspace；
3. 其余代码零改动（QR/回代/solution 写回不变）；
4. 判读：
   - c6/c8 的 pr 0 → ≥0.98 且只错最后 1 元素 ⇒ **K3 确认**（毒值来自 QR 最后一列的 RHS 分量）；
   - pr 不变 ⇒ K3 证伪，下一发转 K1/K2 注入（R_nn=1.0）；
   - 若 K3 打印值良性但写回值仍毒 ⇒ 转 **VP-212**：在 `DataCopyPad(mSolGm[solBase], ...)` 之前打印 ubSol 最后元素 bits，并在写后回读，分离"算术"与"DMA/写回"（F4 分支）。
5. 成本：1 发真机（零本地额度）；与 W17 的 VP-207/208 侧信道互不依赖。

---

## 6. 复现命令

```bash
# 1) fidelity anchors: CPU-sim dumps (read-only kernel)
bash /tmp/vm3-VP-206-dump/run_dump.sh --m=32  --n=16  --k=4 --batch=4 --cores=4 --dump=/tmp/vm3-VP-209-cand/d_c0
bash /tmp/vm3-VP-206-dump/run_dump.sh --m=192 --n=96  --k=4 --batch=4 --cores=4 --dump=/tmp/vm3-VP-209-cand/d_c1
bash /tmp/vm3-VP-206-dump/run_dump.sh --m=32  --n=16  --k=4 --batch=4 --cores=4 --seed=20261018 --dump=/tmp/vm3-VP-209-cand/d_c6
bash /tmp/vm3-VP-209-cand/gen_c8.sh          # c8 inputs via gen_inputs x4

# 2) build + run the candidate dump
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o /tmp/vm3-VP-209-cand/cand_dump /tmp/vm3-VP-209-cand/cand_dump.cpp
/tmp/vm3-VP-209-cand/cand_dump --dir=/tmp/vm3-VP-209-cand/d_c0 --m=32  --n=16  --k=4 --batch=4 --tag=c0 > /tmp/vm3-VP-209-cand/c0.json
/tmp/vm3-VP-209-cand/cand_dump --dir=/tmp/vm3-VP-209-cand/d_c1 --m=192 --n=96  --k=4 --batch=4 --tag=c1 > /tmp/vm3-VP-209-cand/c1.json
/tmp/vm3-VP-209-cand/cand_dump --dir=/tmp/vm3-VP-209-cand/d_c6 --m=32  --n=16  --k=4 --batch=4 --tag=c6 > /tmp/vm3-VP-209-cand/c6.json
/tmp/vm3-VP-209-cand/cand_dump --dir=/tmp/vm3-VP-209-cand/d_c8 --m=768 --n=384 --k=4 --batch=4 --tag=c8 > /tmp/vm3-VP-209-cand/c8.json

# 3) aggregate table + correlations
python3 /tmp/vm3-VP-209-cand/summarize.py

# 4) W16 ledger fingerprint (read-only)
python3 /home/wzh/go/verimode3/instances/VP-209/evidence/dump_ledger.py | sed -n '/V61/,$p'
```

产物副本均在 `instances/VP-209/evidence/`；本实例未调用任何平台提交接口（`cost_tokens_est=0`）。
