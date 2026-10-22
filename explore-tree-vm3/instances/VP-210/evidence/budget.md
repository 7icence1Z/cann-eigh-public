# W17 预算与失败决策树（J3）

> VP-210 元任务，零真机额度。本文件只做计划，不调用平台、不启动 worker。
> 依据：`registry/verification-points.yaml` 的 W17 段（VP-201..VP-210）、`reports/W17-submit-order.md`。

## 1. 预算硬上限

| 项 | 值 | 说明 |
|---|---|---|
| 真机总发数上限 | **10** | 任务书硬约束 |
| 计划首发（一次性实验） | **6** | VP-207、VP-204、VP-201、VP-202、VP-203、VP-205 各 1 发 |
| 预留复测/组合 | **4** | 仅满足触发条件才发（见 submit-order §4） |
| 零额度实例 | 4 | VP-206、VP-208、VP-209、VP-210 |
| 单变体重试上限 | 2 发 | 1 发 + 1 复测；第 2 发仍无新 pr 即判零信息并停止 |
| 单发超时阈值 | 120s（batch=4）/ 150s（VP-205） | 超阈标 RISK，不提交 |
| 入队前置 | 100% 带 `--predicted-pr` | 唯一例外：VP-207 sideband（见 §3） |

6 + 4 = 10，恰好用满上限；任一预留发不满足触发条件即作废，**不得挪用为"再试一次"**。

## 2. 每发失败后的下一步（决策树）

失败分类：`C` 编译失败 / `S` 本地仿真失败 / `G` 闸门拒绝 / `N` 真机 pr 无变化（零信息）/ `W` pr 变差 / `T` 超时 / `P` 平台错误（4xx/5xx/429）。

### 发 #1 — VP-207（W17-V79-probe-sideband，1 发）

```
G（预期：--predicted-pr 命中 7a04…，rc=3）
  └─ 走 sideband 豁免：payload 写 zero_info_waiver，人工确认后入队；不得改数值路径换取新 pr
C/S
  └─ 不发；回滚变体；VP-208 改用历史台账单独完成标定（J1/J2），J4 交叉验证标 INCONCLUSIVE
T
  └─ 缩小 iters（40000→20000）或减少 DMA 次数；仍超时 → 判侧信道不可用，转 VP-209
N（pr 与 V70 相同）
  └─ 预期内，不算失败；读 time 分层
W（pr 变差）
  └─ 说明探针污染了数值路径 → 立即回滚并 FAIL，转 VP-209 数值路线
P（429/5xx）
  └─ 按 worker 退避 [0.5,1,2,4,8]；连续 3 次失败 → 停发，写 INCONCLUSIVE
```

### 发 #2 — VP-204（W17-V77-backsub，1 发）

```
c11 = 1.0            → 机制确认；用预留发 #7 复测，再决定是否还需要 VP-201
c11 不变、c2 不变    → 回代补偿不足以跨阈值；转 VP-201（列主元）
c11 不变、c2 改善    → 部分有效；保留 1 发复测位，转 VP-201
W（pr 变差）         → 回滚并 FAIL；转 VP-202（迭代精化）
C/S                  → 跳过该机制，发 #3 提前到 VP-201
P                    → 同上退避；429 不消耗实验结论
```

### 发 #3 — VP-201（W17-V73-colpivot，1 发）

```
c11 = 1.0                    → 与 VP-204 归因冲突则用预留 #10 做 pivot+backsub 组合
c11 不变、c2 改善            → pivoting 只对部分形状有效；保留复测位
c0/c1/c6/c8 仍全 0           → 毒点与条件数无关：停止精度路线，预算全转 VP-209/W18 数值机制
W                            → 回滚；转 VP-202
C                            → 跳过；用发 #4 顶上
```

### 发 #4 — VP-202（W17-V74-iterrefine，1 发）

```
sol_worst_rel 降 ≥2x   → 一次舍入可修正；用预留 #7 确认 c11
降但 <2x              → 边际收益低；停止该路线，转 VP-203 或 VP-209
不降                  → 误差不是一次舍入可修正；转 VP-209
>120s                 → 标 RISK，不提交；直接转 VP-203
```

### 发 #5 — VP-203（W17-V76-colscale，1 发）

```
κ(R) 改善且 c11/c2 改善 → 列尺度是根因之一；预留 #9 确认毒点相关性
κ(R) 改善、pr 不变       → 数值改善不跨阈值（零信息）；停止该路线
c0/c1/c6/c8 任一变化     → 重要线索：毒点与列尺度相关 → 预留 #9
无改善                   → 排除列尺度；转 VP-205（最后一项精度机制）
```

### 发 #6 — VP-205（W17-V78-reorth，1 发）

```
c11 = 1.0        → 正交性损失是根因；预留 #7 复测
无改善           → W17 精度路线收束：6 发内没有任何机制把 c11 打到 1.0 ⇒ 转 VP-209/W18 毒点机制
>150s            → RISK，不提交；直接收束
```

## 3. 闸门与队列现状（审计时刻事实）

- `enqueue.py --predicted-pr` 命中历史 ⇒ rc=3（实测 T1：fp `7a042418c8154fbf`）；`--mechanism-family` 命中 zero_info 家族 ⇒ rc=4（实测 T2：`sync`）；未命中且无 payload ⇒ rc=2（实测 T3）。
- dry-run 前后 `state/queue.db` 均为 `count=154, max_id=154`，**未新增任何条目**。
- 审计时队列已有 `id=154 / VP-207 / PENDING`（2026-10-19T08:22:29Z），payload 为 `verdict=INCONCLUSIVE` 的占位结果（防 NO_RESULT）。该条目由并行实例入队，**VP-210 未修改它**；注意它没有 `predicted_pr` 信息，worker 串行提交前应人工确认其是否携带 sideband 豁免。

## 4. 止损规则

1. 任意时刻累计真机发数达到 10 → 立即停发，剩余判据写 INCONCLUSIVE。
2. 同一机制家族连续 2 发命中历史指纹（rc=3 或 pr 无变化）→ 该家族标零信息，兄弟候选全部停发。
3. 平台 429 连续 3 次 → 停止本波，保留已得证据。
4. 单实例超预算 15 分钟 → 先落 result.json（INCONCLUSIVE），不硬撑。

## 5. 复算命令

```bash
# 当前队列（只读）
sqlite3 -readonly /home/wzh/go/verimode3/state/queue.db \
  "select count(*), max(id) from submissions;"
# 单条预测 pr 是否零信息（rc=0 命中 / rc=1 未命中）
python3 /home/wzh/go/verimode3/tools/result_fp.py check --pr "<12 个数值>"
# 家族是否已判零信息
python3 /home/wzh/go/verimode3/tools/result_fp.py prune --family <family>
```
