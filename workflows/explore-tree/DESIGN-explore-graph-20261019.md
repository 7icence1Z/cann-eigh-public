# 探索图谱固化 · 设计蓝图（P0–P2）

> campaign：`lstsq` · 2026-10-19 · 目标：把"试错记录"变成"可推导真机全貌的证据图谱"
> 协议兼容：`Standard_Mode_Two` §6.5 探索树协议（卡片 7 字段 + ledger 单调追加）**不修改**，只新增索引/事实/视图三层。

---

## 0. 结论与边界

**能做到**：机制地图（哪些已确证/已排除/未测）、假设×case 证据矩阵、按 EIG 排序的缺口清单、新会话一页摘要。
**做不到（诚实声明）**：golden 具体数值、平台阈值精确值、自动发现关系边（关系靠人工判断）。
**为什么现在做**：过去 16 发额度的浪费全部来自"死路未被结构化记住"；建图成本 < 1 发试错成本的等价物。

---

## 1. 现状与缺口（2026-10-19 实测）

| 已有 | 规模 | 问题 |
|---|---|---|
| `explore/acs/ledger.jsonl` | 21 行，链校验 ok | 只有 `node/parent/status/exit_ref/card` |
| `explore/lstsq/*.md` | 10 张卡（yaml 事实段） | 事实段未索引，只能人读 |
| `trial-ledger.jsonl` | 106 行真机观测 | `exit_ref` 是自由文本，无法 join |
| `verimode3/registry` + `instances/*/result.json` | 102 VP / 10 结论 | 与树无键关联 |

**三个缺口**：①卡片事实未索引 ②只有父子边，缺横向关系 ③结论与证据无对账键。

---

## 2. 数据模型（三层 + 四边）

### L1 节点层（只读，永不改写）
`acs/ledger.jsonl` —— 现有 schema 不动。`node_id` 是主键。

### L2 索引层（派生，可重建）
`acs/index.json` —— 从每张卡的 ` ```yaml ` 段解析：

```json
{
  "node_id": "n02-c-zero-predict",
  "parent": "n-k3-c-last",
  "status": "done",
  "hypothesis": "置 0 C[n-1][k-1] 后 pr 按匹配元素/总元素精确变化",
  "result": "成功",
  "actions": ["复用 VP-206/209 f32 逐位复刻 → 0 mismatch", "..."],
  "evidence": ["instances/VP-302/evidence/pred_table.json", "..."],
  "candidates": ["n02a: C 置 0 + scalar touch 对照", "n02b: 补采未知形状"],
  "exit_ref": "待主控登记",
  "side_effects": [],
  "parse": "strict|loose|raw",
  "card_path": "explore/lstsq/n02-c-zero-predict.md"
}
```

解析策略：`yaml.safe_load` 严格解析 → 失败降级手工逐行 → 再失败写 `parse:"raw"` 并只保留 `card_path`（**绝不因解析失败丢节点**）。

### L3 事实层（不可变，单调追加）
`acs/facts.jsonl` —— 一行一条观测，自带 `prev_hash` 链（与 ledger 同算法，独立链）：

```json
{"fact_id":"f-v215","ts":"2026-10-19T17:47:00+08:00","kind":"real_machine",
 "claim":"把 ubSol 最后一行 4 个元素置 0 后，8 个 pr=0 的 case 跃升到 0.977-0.999",
 "strength":"direct","refs":{"submit_id":"6ad5e1fc193e507d8e13eb15","variant":"W18-V215-lastrowzero","ledger_line":106},
 "cases":{"c0":0.984375,"c1":0.99609375,"c6":0.984375,"c8":0.9990234375},
 "nodes":["n-lastslot-trigger"],"prev_hash":"..."}
```

`kind`：`real_machine | local_sim | platform_rule | literature`
`strength`：`direct`（该实验直接观测）| `indirect`（推理链）| `weak`（单点）

### 四类边（`acs/edges.jsonl`，单调追加，与 parent 正交）

| 边 | 语义 | 回填样例 |
|---|---|---|
| `supports` | A 的证据支持 B | `n02-c-zero-predict → n-lastslot-trigger` |
| `refutes` | A 的证据否证 B | `n09-cross-case → n-k3-c-last`；`n03-c-compensate → 自身收益假设` |
| `alternative` | 同一问题互斥方案 | `n03 ↔ n04 ↔ n05`（QR 精度改进簇） |
| `prerequisite` | A 是 B 的前提 | `n-lastslot-trigger → n-lastslot-numeric` |

### 对账键规范（P0 定，P2 全量接）
- 实验：`vp:VP-215`、`submit:<24hex>`、`ledger:<行号>`
- 变体：`variant:W18-V215-lastrowzero`
- 卡片：`card:<相对路径>`、`artifact:<相对路径>`、`file:<路径>:<行号>`
- 所有 `refs` 值必须命中以上四类前缀之一，否则视图标 `unresolved`。

---

## 3. 视图规格

### ① `matrix` —— 假设 × case 证据矩阵
- 行：有 per-case 证据的节点（来自 `facts.nodes`）；列：c0..c11。
- cell 符号：`+` 支持 / `✗` 反证 / `−` 削弱 / `~` 部分 / `—` 未测；后缀 `实` / `本`。
- 底部附「证据覆盖率」= 有真机证据的 cell 数 / 12×行数。

### ② `map` —— 机制地图（Mermaid）
- 节点按 `status` 着色：`done` 绿 / `dead_end` 灰 / `running` 蓝 / `uncertain` 黄。
- 实线 = parent；虚线 = supports/refutes/alternative/prerequisite（标签区分）。

### ③ `gaps` —— 缺口清单（EIG 排序）
```
EIG = Σ_cases(影响面 × (1 - 证据强度)) × 可执行性(0/1)
```
- 输入：`status∈{running,uncertain}` + 卡片 `candidates` + 未被任何 fact 覆盖的 case。
- 输出四列：假设 / 影响 case / 现有证据 / EIG 星。

### ④ `brief` —— 一页摘要
- 确证机制（facts 中 `direct` 且节点 `done`）
- 已排除方向（`dead_end` + 反证 fact）
- 未测缺口（gaps 前 3）
- 下一步（EIG 最高 1 条 + 预算）

---

## 4. 任务分解与验收

### P0（✅ 2026-10-19 已落地）

| # | 交付 | 验收结果 |
|---|---|---|
| 1 | `explore/tools/explore_view.py`（index/fact-add/facts-verify/matrix/gaps/brief） | 6 子命令可用 |
| 2 | `acs/index.json` | **23 节点，strict=22 / loose=1 / raw=0**（验收线 raw ≤1） |
| 3 | `acs/facts.jsonl` | **13 条事实，链校验 ok**；覆盖 V61/V62/V67/V70/V71/V214/V215/V216 + 3 条本地 |
| 4 | `matrix` / `gaps` / `brief` | 矩阵 **48/276 = 17.4% 覆盖率**；gaps 输出 6 条（含 3 条候选）；brief 四段齐全 |
| 5 | `acs/SNAPSHOT-20261019.md` | 6.4 KB 全貌快照（brief + matrix + gaps + 解读） |

**P0 期间新增的知识（由视图直接暴露）**：`n-lastslot-div-rounding` 死路（V216 零收益）证明最后槽偏差 >> 1 ulp，指向 `n-lastslot-c-error`（C 的结构性误差）。

---

## 4bis. 夜间自动化接入（L0 + L1，2026-10-19 落地）

### 诊断（实证）

| 现象 | 数据 | 归因 |
|---|---|---|
| 信息产出了但被丢 | W19 十个实例全部产出 `exploration` + 卡，`graph.py` 的 COLLECT 只 enqueue（L223/349/364），ledger/facts 不动 | **缺吸收层** |
| 状态不一致 | VP-207/208/209 的 `result.json=PASS`，`vp_state=INCONCLUSIVE`；VP-301 反向 | **缺对账** |
| 波次静默死亡 | W5 的 VP-25…30 停在 READY，无 result.json | **缺健康检查** |

**结论**：不是「缺一个 LLM」，而是缺**吸收 → 对账 → 裁决**三层。

### L0 `tools/absorb_wave.py`（确定性，无 LLM）

```
result.json(exploration) ──→ ledger.jsonl（append，重复跳过）
                        ──→ facts.jsonl（独立链，按 refs.vp 去重）
                        ──→ reports/absorb-<wave>.json（对账 + 健康）
```

- 用法：`python3 tools/absorb_wave.py --wave W19 [--dry-run] [--no-facts]`
- 实测（W19）：节点已存在 10 / 跳过；**facts 13 → 21**；捕捉 **VP-301 状态不一致**（vp_state=INCONCLUSIVE，result=PASS）；未启动 0。
- 退出码：有 BLOCKED（parent 缺失等）返回 1，便于夜间脚本早停。

### L1 `tools/master_wave.sh` + `prompts/master-wave.md`（1 个 LLM 会话）

- 输入：absorb 报告 + index + ledger + facts + 每实例 result/notes + 卡。
- 输出：①每张卡的**第②段裁决**（只改该段）②`explore/acs/master-<wave>.json`（nodes/eig/next_wave/health）。
- 权限（用户 2026-10-19 选定）：**可写卡裁决段**，不碰 `ledger.jsonl` / `facts.jsonl` / `result.json` / registry。
- 护栏：
  - 起前自动备份全部卡 → `explore/acs/cards-backup-<wave>/`
  - 跑后 schema 自检（缺字段即非零退出）
  - 预算 25 min / 120 steps；无证据的裁决只能写「存疑」
- **坑（已修）**：沙箱把 `~/.reasonix-local/.env` 绑成 `/dev/null` → `missing env DEEPSEEK_API_KEY`；脚本内从 `~/.reasonix/.env` 兜底注入（不回显）。

### 夜间 SOP（无人值守）

```
20:00  bash tools/launch_wave.sh W<n> 10
       （实例各自写 result.json + 探索卡）
~21:30 python3 tools/absorb_wave.py --wave W<n>     # L0
~21:35 bash tools/master_wave.sh W<n>               # L1（25 min）
早上  看 explore/acs/SNAPSHOT-*.md + master-W<n>.json
       人工确认 next_wave 后再 launch（L2 不自动启动）

### P1
5. `acs/edges.jsonl` 8–10 条关键边（人工）
6. `map`（Mermaid）+ `brief` 一页摘要
7. 与 `trial-ledger.jsonl` 行号双向对账（`ledger:<行号>` 全命中）

### P2
8. 与 `verimode3/registry` + `instances/*/result.json` 自动对账（`vp:` 前缀）
9. 跨 campaign 复用：把 `explore_view.py` 提升为 `Standard_Mode_Two/scripts/` 全局工具

---

## 5. 纪律（违反即作废）

1. **`ledger.jsonl` 永不改写**（单调追加 + 哈希链）；索引层/事实层是派生或独立链。
2. **agent 只读不写**：10 路并发写会破链；`facts`/`edges` 由主控串行写。
3. **卡片 7 字段不扩**：扩展一律放 L2 索引，保证历史卡合规。
4. **解析失败不丢节点**：降级 `parse:"raw"`，视图标 `?`。
5. **每条 fact 必须带 `refs`**：无对账键的结论视为不合格（视图不计入证据覆盖率）。

---

## 6. 风险与降级

| 风险 | 降级 |
|---|---|
| 卡片 yaml 解析脆弱（中文键/自由文本） | 三级解析；失败只保留 raw |
| 关系边主观 | 只登记有 fact 支撑的边；标注 `confidence` |
| 过度工程（节点少） | P0 只做 4 视图，不做 DB/服务 |
| 视图与台账漂移 | `matrix` 每次从 facts 重建，不缓存 |

---

## 7. 与"推导真机全貌"的对应关系

| 真机全貌问题 | 由谁回答 |
|---|---|
| 哪些机制已被真机确证？ | `brief` 确证段 + `matrix` 的 `+实` |
| 哪些方向已被排除？ | `map` 灰节点 + `gaps` 反证列 |
| 每个 case 还是黑箱？ | `matrix` 的 `—` 列 + 覆盖率 |
| 下一发打哪？ | `gaps` EIG 第一行 |
| 为什么过去浪费了额度？ | `memory` 里 8 条 dead_end + 反证 fact 链 |
