# W17 提交顺序（EIG/成本排序 + 零信息闸门）

> 生成者：VP-210（元任务，零真机额度）。本文件**不触发任何提交**；真正提交由 `submit/worker.py` 串行执行。
> 数据源：`registry/verification-points.yaml`（W17 的 10 个 VP）、`canjudge/lstsq/trial-ledger.jsonl`（103 行）、`state/fp.db.json`、`tools/result_fp.py`。
> 生成时间：2026-10-19T16:25+08:00。证据：`instances/VP-210/evidence/{fp_audit.json,budget.md,rollback.md,compliance_grep.txt}`。

## 0. 先验结论（决定排序的两条硬事实）

1. **历史同源率 82/103 = 79.6%**：`trial-ledger.jsonl` 的 103 条提交只有 21 个唯一指纹（`result_fp.fp_of`，6 位定点）。W8-W12 段 38 行仅 7 个指纹，W15 段 25 行仅 8 个指纹。
2. **W17 至少 1 个候选必然零信息**：`VP-207 / W17-V79-probe-sideband` 的判据 J3 要求「sol 与 V70 逐位相同」⇒ 预测 pr 必然等于 `W16-V70-normV` 的 `7a042418c8154fbf`（历史成员：W16-V70-normV、W16-V71-clamp128）⇒ `enqueue.py --predicted-pr` 必拒（实测 rc=3）。这是**预期行为**，必须用显式 sideband 豁免放行（见 §3）。
3. 任务书称「34 个基线指纹」；实测口径：W13 及以前共 **34 行**提交，其唯一指纹为 **8 个**；全台账唯一指纹 **21 个**。差异已在 `fp_audit.json.ledger.note_34_baseline` 标注，不影响闸门判定。

## 1. EIG 打分规则（可复核）

| 分 | 含义 |
|---|---|
| 5 | 直接决定一个未决分支（c11 能否到 1.0 / 毒值量级能否读出） |
| 4 | 强区分两个主要假设 |
| 3 | 中等，可排除一个次级机制 |
| 2 | 弱，较可能重复已知结论 |
| 1 | 几乎确定零信息 |

成本 = 真机发数（主）+ 实例分钟（次）。零额度任务的真机成本为 0，单独排「Phase 0/2」。
同分 tie-break：① 预测指纹与历史同源概率更低者优先；② 改动面更小/编译风险更低者优先。

## 2. 提交顺序表

| 序号 | VP | 变体 | 类型 | EIG | 真机发数 | 分钟 | EIG/发 | 依赖 | 预测指纹风险 | 失败即转 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | VP-206 | W17-V206-target | 本地 f32 靶点定位 | 5 | 0 | 30 | — | — | 无（不产生 pr） | 靶点分散 → 201；集中在回代 → 204 |
| 2 | VP-209 | W17-V209-mech-enum | 本地机制枚举 | 4 | 0 | 25 | — | VP-206 | 无 | 无候选可证伪 → 207 探针 |
| 3 | VP-207 | W17-V79-probe-sideband | 真机探针（time 侧信道） | 5 | 1 | 25 | **5.0** | — | **1.00（必中 7a04…）** | 闸门 rc=3 → 走 §3 豁免；time 无分层 → 208 判 NEGATIVE，转 209 |
| 4 | VP-208 | W17-V208-calib | 本地标定/判读表 | 3 | 0 | 15 | — | **VP-207** | 无 | 波动 > 档间差 → NEGATIVE，停发探针复测 |
| 5 | VP-204 | W17-V77-backsub | 真机 two-float 回代 | 4 | 1 | 25 | **4.0** | — | 0.55（只改最后 1~2 元素） | c11 不变 → 201；pr 变差 → 回滚并转 202 |
| 6 | VP-201 | W17-V73-colpivot | 真机列主元 QR | 4 | 1 | 25 | **4.0** | — | 0.40（顺序变、阈值未必跨） | c0/c1/c6/c8 仍 0 → 毒点与条件数无关，转 209；编译失败 → 跳过 |
| 7 | VP-202 | W17-V74-iterrefine | 真机迭代精化 | 3 | 1 | 30 | **3.0** | — | 0.35 | sol_worst_rel 未降 → 排除一次舍入，转 209；>120s → RISK 不提交 |
| 8 | VP-203 | W17-V76-colscale | 真机列均衡 | 2.5 | 1 | 25 | **2.5** | — | 0.35 | 无改善 → 排除列尺度；c0/c1 变化 → 追加复测（预留发） |
| 9 | VP-205 | W17-V78-reorth | 真机两遍投影 | 2 | 1 | 20 | **2.0** | — | 0.35 | >150s → RISK 不提交；无改善 → 精度路线收束，预算全转毒点 |
| 10 | 预留 | — | 条件触发（最多 4 发） | — | ≤4 | — | — | 见 §4 | 每次入队前重跑 result_fp | 命中即拒 |

**真机发数合计：6 + 4 预留 = 10（≤10 上限）。** 零额度：VP-206/208/209/210，共 0 发。

排序理由（关键三处）：

- **VP-207 第 1 个真机发**：它是唯一能直接读出毒值量级的实验，且 VP-208 依赖它；虽然预测指纹必中（零信息），但其信息在 **time 通道**而非 pr，属于闸门的合法例外。
- **VP-204 先于 VP-201**：两者 EIG 同为 4、成本同为 1 发；VP-204 的假设更窄（c11 距 1.0 仅 4.17e-4），且改动面更小（只动回代段），tie-break 胜出。若 VP-204 直接命中 c11=1.0，VP-201 的预算可省下转为复测。
- **VP-205 最后**：预期 wall_ms ~1.8x，超时风险最高，且 EIG 最低。

## 3. 零信息闸门执行规范（强制）

所有 W17 入队命令**必须**二选一：

```bash
# 常规：带预测 pr（12 个逗号分隔数值；可从本地仿真/复现预测）
python3 submit/enqueue.py --vp VP-204 --instance VP-204 \
  --payload-file instances/VP-204/result.json \
  --predicted-pr "<p0>,<p1>,...,<p11>" --mechanism-family backsub

# 例外：仅 VP-207 探针（数值路径零改动，pr 必与 V70 同源）
#   必须显式记录 waiver，不得静默省略 --predicted-pr：
python3 submit/enqueue.py --vp VP-207 --instance VP-207 \
  --payload-file instances/VP-207/result.json \
  --zero-info-waiver "sideband:time-not-pr; predicted_fp=7a042418c8154fbf; VP-208 consumes time"
```

> 注：`enqueue.py` 当前**没有** `--zero-info-waiver` 参数；在 worker/enqueue 增加该参数前，VP-207 只能人工入队并在 payload 里写 `zero_info_waiver` 字段。**任何其它候选不得省略 `--predicted-pr`**。实测：T1 rc=3（命中拒）、T2 rc=4（家族剪枝）、T3 rc=2（未命中但无 payload，队列 154→154 无新增）。

家族剪枝：`--mechanism-family` 命中 `state/fp.db.json.families.<fam>.zero_info` 且 `signal` 为空 ⇒ rc=4。当前仅 `sync` 家族被标零信息（W10-C2）。W17 的 6 个家族均未登记，首次入队后由 `result_fp.py record` 回填。

## 4. 预留 4 发的触发条件（不满足则不发）

| 预留发 | 触发条件 | 目的 |
|---|---|---|
| #7 | VP-204 或 VP-201 首次出现 c11=1.0 | 复测确认（排除噪声/单次侥幸） |
| #8 | VP-207 time 分层成功但档间差 < 3× 波动 | 加大 iters 倍数复测（VP-208 建议值） |
| #9 | VP-203 的 c0/c1/c6/c8 任一 pr 变化 | 毒点与列尺度相关的确认发 |
| #10 | VP-204 与 VP-201 都改善但归因冲突 | 组合变体（pivot+backsub）区分归因 |

每条预留发入队前必须重跑 `tools/result_fp.py check`；命中历史指纹则**不发**，改为写零信息结论。

## 5. 复现命令

```bash
cd /home/wzh/go/verimode3
python3 /tmp/vm3-VP-210-audit/audit.py          # 台账指纹统计（只读）
bash   /tmp/vm3-VP-210-audit/dryrun_gate.sh     # 闸门 dry-run（不真入队）
bash   /tmp/vm3-VP-210-audit/compliance.sh      # f32/double/写回路径 grep
```
