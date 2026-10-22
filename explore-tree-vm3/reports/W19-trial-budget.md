# W19 真机预算与试错序列（VP-310 · n10-budget · 元任务，零额度）

> 生成：2026-10-19 17:15 CST ｜ 实例：`instances/VP-310/` ｜ 额度消耗：**0 发**
> 只读源：`verimode3/registry/verification-points.yaml`（W17/W18/W19）、`verimode3/instances/VP-20x|21x|30x/`、
> `verimode3/reports/W17-RESULTS-20261019.md`、`canjudge/lstsq/trial-ledger.jsonl`（md5 `b45306625f01fd9283f5d5eeff9c1f82`，104 行）。
> 机器可判证据：`instances/VP-310/evidence/{tree_snapshot,eig_table,ledger_fingerprints}.json`。

---

## 0. 结论（先行）

| 项 | 结论 |
|---|---|
| **J1 探索树** | 23 节点：**存活 14 / 死路 3 / 未决 1 / 已结算 5**；W18 三节点 `unstarted`（目录不存在），W19 九节点 `running`（无 result.json）。快照见 `evidence/tree_snapshot.json`。 |
| **J2 三发序列** | **E1 = VP-211（C 置 0）→ 若 flat 发 E2 = VP-212（R_nn=1.0）→ 若仍 flat 发 E3 = VP-213（ubSol 哨兵）**。每发都写死 4 支判读（confirm / flat / partial / build-fail），见 §2。 |
| **J3 EIG** | E1 **1.188 bit**（可区分 3 类，一次终止概率 0.65）> E2 = E3 **0.748 bit**（条件 EIG 0.863 / 0.971）≫ E6 0.459 > E7 0.326 > E5 0.292 ≫ **E4（VP-301 纯 PRINTF 探针）0.021 bit，PRINTF 不可见时恒 0**。累计 1.782 ≤ H(prior)=1.871，符合链式法则。 |
| **J4 不发** | **不发**：n-reorth（V78，H²=I）、n-iterrefine（V74，n64 恶化 4.41x）、n-backsub-win（V77，误差不在末行）、n01-c-bits（纯探针，EIG≈0.02）、VP-303/304/306（修复候选，非诊断发；E1 确认后至多 1 发）。 |
| **J5 停止** | **连续 2 发零信息**（12 维 pr 指纹与发前逐位相同且无新 stdout/sideband）⇒ 停止真机试错，转本地复刻（VP-302/307）或换路线（H4 平台容差/比较）。另有额度护栏（剩余 <5 发停）与单发时限 30 min。 |
| **额度** | 题目配额 **50/日**（`config/verimode3.env:8`）；任务书口径共享账号剩 **约 47 发**。3 发 = 剩余额度的 **6.4%**，留 44 发给修复/复测。 |

**关键修正（本报告最重要的发现）**：W19 的 10 个节点里**没有任何一个"干预式 K3 判决"实验**——VP-301 只是纯 PRINTF 读 bits，而真机 stdout 可见性从未被证实（W17 正是因此造了 time sideband）。因此第 1 发必须用 **W18 的 VP-211**（读 bits + 置 0，一行 `SetValue` 的差别），而不是 VP-301。否则第一发极可能是零信息发。

---

## 1. J1 探索树快照

生成器：`/tmp/vm3-VP-310-snapshot.py`（只读，可重跑）；产物：`instances/VP-310/evidence/tree_snapshot.json`。

```
python3 /tmp/vm3-VP-310-snapshot.py
# {"status_counts": {"alive": 14, "dead": 3, "open": 1, "settled": 5}, "nodes": 23}
```

| 桶 | 节点 |
|---|---|
| **存活 14** | n-k3-c-last, n-c-zero-shot, n-r-one-shot, n-writeback-probe, n01-c-bits, n02-c-zero-predict, n03-c-compensate, n04-mgs2, n05-pivot-static, n06-colscale-probe, n07-c-pollution, n08-tolerance, n09-cross-case, n-colscale |
| **死路 3** | n-iterrefine（V74）, n-backsub-win（V77）, n-reorth（V78） |
| **未决 1** | n-colpivot（V73：本地 `nswap=0` 无判别力，机制未被否证，真机仍可验） |
| **已结算 5** | n-f32-replica（VP-206）, n-probe-sideband（VP-207）, n-time-calib（VP-208）, n-submit-order（VP-210）, n10-budget（本实例） |

三波实况：

| 波 | 节点 | 状态 | 证据 |
|---|---|---|---|
| W17 | VP-201..210 | 全 `done`：5 PASS / 4 FAIL / 1 INCONCLUSIVE | 各 `instances/VP-20x/result.json`；汇总 `reports/W17-RESULTS-20261019.md` |
| W18 | VP-211/212/213 | **`unstarted`**（`instances/VP-21x/` 目录不存在） | `ls instances/VP-21*` 无输出 |
| W19 | VP-301..309 | **`running`**（目录存在、`evidence/` 空、无 result.json） | 快照 `generated_at` 时刻 |
| W19 | VP-310 | `settled`（本实例） | `instances/VP-310/result.json` |

树形（root 的 6 个一级分支）：

```
root
├─ n-k3-c-last (alive)          ← 假设：毒值 = C[n-1][k-1]
│   ├─ n-c-zero-shot (W18, alive)      n-r-one-shot / n-writeback-probe
│   ├─ n01-c-bits / n02-c-zero-predict / n03-c-compensate
│   ├─ n06-colscale-probe / n07-c-pollution / n08-tolerance / n09-cross-case
│   └─ n-probe-sideband (settled)
├─ n-qr-err (alive)
│   ├─ n-colpivot (open) / n-colscale (alive) / n-reorth (dead)
│   └─ n04-mgs2 / n05-pivot-static
├─ n-backsub (dead_end)  ├─ n-iterrefine (dead) └─ n-backsub-win (dead)
├─ n-f32-replica (settled)
├─ n-submit-order (settled)
└─ n10-budget (settled)
```

> 说明：`n-k3-c-last` 保持 **alive**，不因 VP-209 的 PASS 改判——VP-209 是**本地**唯一自洽筛选，尚无真机判决（`instances/VP-209/result.json` J5 明写"next free W18 shot = VP-211"）。

---

## 2. J2 ≤3 发试错序列（决策树，判读全部写死）

### 发 1 — `n-c-zero-shot`（VP-211，W18 定义，1 发）

**改动**：以 `work/W16-V70-normV` 为底；QR 循环结束、回代前，对 `b == batch-1`：
`PRINTF("K3PROBE bits=%d val=%f")` → **`ubC.SetValue(mN-1, 0.0f)`** → 写回 `BT[k-1][n-1]`。
（registry `verification-points.yaml:2136-2171`；VP-301 的打印骨架可直接复用，只多一行 SetValue。）

**判读基准（12 维 pr 指纹，逐位可比）**：

| 指纹 | c0 | c1 | c2 | c6 | c8 | c11 | 来源 |
|---|---|---|---|---|---|---|---|
| `V70`（发前基线） | 1.0 | 0 | 0.750977 | 0 | 0 | 0.999583 | ledger line 101 |
| `V61`（C/x_last 置 0 的预期） | 0.984375 | 0.998047 | 0.751302 | 0.984375 | 0.999674 | 0.99875 | ledger line 92 |

`V61 = V62`（置 0 与置 1 指纹完全相同，line 92/93）⇒ 该判据对"置 0"与"置 1"不可区分，只对"大值/污染是否被消除"敏感——这正好是 K3 要判的东西。

| 分支 | 观测 | 判读 | 下一发 |
|---|---|---|---|
| **(a) confirm** | c6/c8 `0 → ≥0.98` **且** c0 `1.0 → 0.984375`（命中 V61 指纹） | **K3 确认**：C[n-1][k-1] 就是毒源 | **停止试错**；转修复：R1 = C 置 0 永久化（约 3 行），R2 = R1 × 列均衡（VP-306） |
| **(b) flat** | 12 维 pr 与 V70 **逐位相同** | K3 否证（C 不是毒源，或不是唯一毒源） | **发 2（E2）** |
| **(c) partial** | 只有部分 case 变（如 c6 变、c8 不变） | H5 形状分叉 | 先跑 VP-307 离线定位未变形状的注入步；真机按形状分组各 1 发（**消耗另计，破 3 发上限**） |
| **(d) build/RE 失败** | 编译 rc≠0 或 c0 即 RE | 零信息（改动相关） | 修复构建后重跑**同一发**；连续 2 次同类失败 ⇒ 停（J5） |

**附带产出**：`PRINTF bits` 若平台 stdout 可见，直接读出 C 的位模式（VP-209 预测 |C|∈[0.27,0.86]、指数正常）；不可见也不损失判读（(a)/(b) 只依赖 pr）。

### 发 2 — `n-r-one-shot`（VP-212，仅当 E1 = flat）

**改动**：QR 后、回代前对 `b==batch-1` 读 `AT` 第 n-1 列对角元 → `PRINTF bits` → `SetValue(n-1, 1.0f)` → 写回（`verification-points.yaml:2172-2191`）。

| 分支 | 观测 | 判读 | 下一发 |
|---|---|---|---|
| **(a) confirm** | pr 指纹离开 V70（尤其 c6/c8 上升） | H2（分母 R_nn）确认 | 停止试错；修复 = 回代分母保护（clamp/条件化），并复测 |
| **(b) flat** | 12 维 pr 逐位相同 | H2 否证 | **发 3（E3）** |
| **(c) partial** | 部分 case 变 | H5 | 按形状分组，同 E1(c) |
| **(d) build/RE** | — | 零信息 | 修复重跑 1 次，再失败停 |

### 发 3 — `n-writeback-probe`（VP-213，仅当 E1/E2 都 flat）

**改动**：写回前对 `b==batch-1` 把 `ubSol[(n-1)*k+(k-1)]` 置哨兵 `0.0f`，并打印邻域 4 元素 bits（`verification-points.yaml:2192-2211`）。
**注意**：只打印不改值等于 E4（零信息）；**必须带哨兵写入**才有干预。

| 分支 | 观测 | 判读 | 下一发 |
|---|---|---|---|
| **(a) confirm** | pr 改善/指纹改变 | H3（写回/组装路径）确认 | 停止试错；修复 = 写回路径 sanitize + 复测 |
| **(b) flat** | 12 维 pr 逐位相同 | H3 否证 ⇒ 只剩 H4（容差/比较）/H6（多 batch） | **触发 J5 停止条件（连续 2 发零信息）**：停真机，转本地复刻/平台侧信息 |
| **(c) partial** | 部分变 | H5 | 同 E1(c) |

**决策树（一句话版）**：`E1 --confirm--> STOP/修复`；`E1 --flat--> E2 --confirm--> STOP`；`E2 --flat--> E3 --confirm--> STOP`；`E3 --flat--> STOP（转本地/换路线）`。

---

## 3. J3 EIG 计算与排序证明

模型（`/tmp/vm3-VP-310-eig.py`，可重跑）：6 个互斥原因，先验来自 VP-209（K3 唯一自洽）：

| 假设 | 内容 | 先验 |
|---|---|---|
| H1 | K3：毒值 = C[n-1][k-1]（x=C/R） | 0.60 |
| H2 | K1/K2：回代分母 R_nn（恒 ±1e-2） | 0.10 |
| H3 | 写回/组装路径污染 | 0.10 |
| H4 | 平台容差/比较逻辑 | 0.10 |
| H5 | 形状分叉 | 0.05 |
| H6 | 多 batch 循环/代码生成 | 0.05 |

`EIG = H(prior) − Σ_o P(o)·H(posterior|o)`；H(prior)=**1.871 bit**，理论上限 log2(6)=2.585。

| 实验（各 1 发） | EIG（加权） | EIG（均匀先验） | 可区分结果数 | 排序 |
|---|---|---|---|---|
| **E1 n-c-zero-shot（VP-211）** | **1.1884** | 1.2516 | 3 | **1** |
| E2 n-r-one-shot（VP-212） | 0.7476 | 1.2516 | 3 | 2 |
| E3 n-writeback-probe（VP-213） | 0.7476 | 1.2516 | 3 | 2 |
| E6 n06-colscale-probe（VP-306） | 0.4594 | 0.7793 | 4 | 3 |
| E7 n04-mgs2（VP-304） | 0.3264 | 0.6773 | 4 | 4 |
| E5 n03-c-compensate（VP-303） | 0.2921 | 0.6538 | 4 | 5 |
| **E4 n01-c-bits（VP-301，纯探针）** | **0.0206** | 0.0268 | 3 | **末位** |

**为什么这个排序合理**（三条独立论证）：

1. **先验 × 终止能力**：E1 的一次终止概率 = P(H1)+P(H5) = **0.65**；E2/E3 各只有 0.15。同样 1 发成本，E1 的期望"剩余问题规模"下降最多。
   E2 与 E3 的 EIG 相同（各 0.748），排 E2 在前的理由：E2 与 E1 在同一代码位置（QR 后/回代前），可直接复用 E1 的构建与仿真管线，实施成本更低；E3 需额外定位 `ubSol` 写回路径。
2. **条件 EIG 链**：E1 flat 后（P=0.35），E2 的条件 EIG = **0.8631 bit**（后验只剩 H2/H3/H4/H6）；E2 flat 后，E3 = **0.9710 bit**（只剩 H3/H4/H6）。加权累计 = `1.1884 + 0.35×0.8631 + 0.30×0.9710 = 1.7818 ≤ 1.871`，符合链式法则（脚本内有 chain_check）。
3. **纯探针为何末位**：VP-301 不该数值，pr 必然与 V70 逐位相同；其唯一信息是 stdout 里的 C bits。而 H2/H3/H4/H6 下 C 同样"正常"（VP-209 预测 |C|∈[0.27,0.86]），所以"bits_normal"在 5/6 个假设下都会出现——即使 PRINTF 100% 可见，EIG 也只有 **0.0217 bit**；不可见时恒 0。**VP-301 的 J5 判据"|C|∈[0.2,1.0] ⇒ K3 确认"在逻辑上不可判定**（H1 与 H2-H4 的 C 都正常），必须改成"置 0 后的 pr 指纹"判据。

**敏感性**（`eig_table.json.sensitivity`）：
- P(H1) ∈ {0.4,0.5,0.6,0.7,0.8} ⇒ E1 EIG ∈ {1.14,1.14,1.09,0.97,0.78}，**在所有情形下仍排第 1**（E2/E3 同先验下 ≤0.86）。
- PRINTF 可见性 p ∈ {0,0.5,1} ⇒ E4 EIG = {0, 0.011, 0.022}，**永远不改变排序**。

---

## 4. J4 哪些节点不发（省额度清单）

| 节点 | 发数 | 不发理由（可复现证据） |
|---|---|---|
| **n-reorth（V78 / VP-205）** | 0 | 数学死路：`H = I-2v̂v̂ᵀ` 是对合矩阵，第二遍投影 = 撤销第一遍（`instances/VP-205/result.json`；本地 `bad_sol=256/256`）。要重正交必须换 CGS2 → 已另立 n04-mgs2。 |
| **n-iterrefine（V74 / VP-202）** | 0 | n64 恶化 **4.41x**，C++ 复刻交叉验证排除实现 bug（`instances/VP-202/result.json`）。 |
| **n-backsub-win（V77 / VP-204）** | 0 | 与 V70 比 1.0004x/0.9996x；最坏误差在 n/2 邻域、不在最后 1~2 行；回代只占误差 2.9e-7（`instances/VP-204/result.json`）。 |
| **n01-c-bits（VP-301）作为独立发** | 0 | 纯 PRINTF、不改数值 ⇒ pr 与 V70 逐位相同；EIG 0.021 bit（PRINTF 不可见时 0）。**bits 打印并入 E1**，零边际成本。 |
| **n03-c-compensate（VP-303）** | 0（诊断期） | EIG 0.292：two-float 只改 1e-7 级舍入，而容差是 1e-4 级；作为"修复验证"保留，仅在 E1 confirm 后至多 1 发。 |
| **n04-mgs2（VP-304）** | 0（诊断期） | EIG 0.326：重写 QR 数据通路，失败模式与 V78 不同但成本高；E1 confirm 后作为 R2 备选。 |
| **n06-colscale-probe（VP-306）** | 0（诊断期） | EIG 0.459 但属修复候选；本地 n64 已 3.12x 改善，无需再花 1 发"证明它有效"，直接并入修复验证。 |
| **n05-pivot-static（VP-305）** | 0 | 本地 harness 已证 `nswap=0`（MakeMatrix 列范数单调），静态实验只回答"病态数据下是否有用"；**不建议真机发**，除非静态实验给出 >3x 改善。 |
| **n02/07/08/09（离线）** | 0 | 零额度，全部先跑；产出用于 E1/E2/E3 的判读（尤其 VP-302 的 12-case 预测表、VP-308 的 pr 分母反推）。 |
| **W18 的 n-writeback-probe** | 0（条件性） | 仅当 E1/E2 都 flat 才发；E1 或 E2 confirm 后不发。 |

**保留可选 1 发**：`n-colpivot`（V73）。本地 FAIL 只是 harness 无判别力（`nswap=0`），机制未被否证；若 VP-305 静态实验在病态数据上给出改善，再发 1 发（排在所有修复验证之后）。

---

## 5. J5 停止条件（机器可判定）

1. **零信息定义**：一发结束后，同时满足
   (i) 12 维 pr 向量与发前**逐位相同**（容差 0，直接比对 `ledger_fingerprints.json` 格式），
   (ii) 无新的 `c*` 状态变化（Pass/Wrong Answer/RE 全同），
   (iii) 无新的 stdout/sideband 读数（PRINTF 无输出且 time 落在基线 ±8.07 µs 内）⇒ 判"零信息"。
2. **停止规则**：**连续 2 发零信息** ⇒ 立即停止真机试错，转：
   - 本地复刻（VP-302 预测表 / VP-307 注入步定位）**或**
   - 换路线（H4：平台容差/比较逻辑；需要平台侧信息或换 case 选择，不再消耗试错发）。
3. **计数细则**：
   - `partial`（部分 case 变）**不算**零信息（提供 H5 分叉信息）；
   - 编译错误若由改动本身引起（如 V72 `double` → Compile Error，ledger line 103）**计入**零信息；
   - 构建环境/上传导致的失败（与代码无关）修复后重跑同一发，**不计入**；连续 2 次同类失败按零信息处理。
4. **额度护栏**：剩余额度 < **5 发** ⇒ 停止试错，只保留复测/最终提交预算。
5. **时间护栏**：单发从提交到判读 > **30 min** 未出结果 ⇒ 落 INCONCLUSIVE，不占下一发预算继续等。
6. **终止后的默认路线**：E1 confirm → 修复 R1（C 置 0 永久化）→ 1 发验证 → R2（× 列均衡）→ 1 发验证 → 预留 2 发复测；全程 ≤5 发。

---

## 6. 额度核算（硬事实）

| 项 | 值 | 来源 |
|---|---|---|
| 题目配额 | **50/日** | `config/verimode3.env:8`「70s 闸门 + 50/日配额」 |
| 共享账号剩余（任务书口径） | **约 47 发** | 本实例任务书 §一；与 50 − 3（V70/V71/V72 三发）一致 |
| ledger 最后 quota 记录 | `before 3 → after 0`（10-19T07:40:06） | `trial-ledger.jsonl:101-103` |
| 之后一条（09:02） | `W16-baseline-via-shared-cookie`，`quota: null`（共享 cookie 通道） | `trial-ledger.jsonl:104` |
| ledger 总量 | 104 行 / 104 唯一 variant / 24 行有 source_md5（0 重复） | `evidence/tree_snapshot.json.sources` |
| 本波计划消耗 | **3 发**（E1+E2+E3 全走到底） | 6.4% of 47 |
| 备用 | 44 发（修复 R1/R2 验证 + 复测） | — |

---

## 7. 复现命令

```bash
cd /home/wzh/go/verimode3

# J1 探索树快照（只读）
python3 /tmp/vm3-VP-310-snapshot.py
python3 -m json.tool instances/VP-310/evidence/tree_snapshot.json >/dev/null && echo OK

# J2 判读指纹（V61/V70 12 维 pr，只读 ledger）
python3 /tmp/vm3-VP-310-fingerprints.py
python3 -m json.tool instances/VP-310/evidence/ledger_fingerprints.json >/dev/null && echo OK

# J3 EIG 表（纯计算，零额度）
python3 /tmp/vm3-VP-310-eig.py
python3 -m json.tool instances/VP-310/evidence/eig_table.json >/dev/null && echo OK

# 交叉核对：W17 汇总与 W18 未启动
head -40 reports/W17-RESULTS-20261019.md
ls instances/VP-211 instances/VP-212 instances/VP-213   # 三者均不存在 => unstarted
```

**复现所需的脚本**已随 `instances/VP-310/evidence/` 落地副本（`regen_*.py`），不依赖 `/tmp` 生命周期。

---

## 8. 风险与限制（不掩盖）

1. **先验是主观的**：H1=0.60 来自 VP-209 的本地唯一自洽性，不是真机证据。EIG 排序在 P(H1)∈[0.4,0.8] 下稳健，但绝对数值会变。
2. **判读依赖平台 pr 口径**：`pr = 匹配元素/总数`、容差 `1e-4+1e-4|x|` 是从历史 ledger 反推的（VP-308 正在验证）；若口径有变，V61 指纹可能不逐位复现。
3. **PRINTF 真机可见性未证实**：本报告已把它降级为"附带信息"，三发判读全部只依赖 pr/RE，不依赖 stdout。
4. **W18 未启动是当前最大结构性风险**：W19 的 10 个节点完成后再补 VP-211，会多等一轮；建议主控在收 W19 卡后**立即**把 VP-211 排为下一发（其代码 = VP-301 骨架 + 一行 `SetValue`）。
