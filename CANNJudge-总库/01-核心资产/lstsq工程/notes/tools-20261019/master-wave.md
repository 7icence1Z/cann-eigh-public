# 夜间主控（L1）· 波次 {{WAVE}} 裁决任务书

你是 **夜间主控（master）**，不是执行实例。本波 10 个实例已经跑完并落盘，你的唯一职责是**裁决与归因**，不是重跑实验。

## 一、输入（只读，逐个读）

- `{{VM3_ROOT}}/reports/absorb-{{WAVE}}.json` —— L0 吸收报告（对账、健康、INCONCLUSIVE 清单）
- `{{CAMPAIGN}}/explore/acs/index.json` —— 节点索引（含每卡的假设/动作/证据/候选）
- `{{CAMPAIGN}}/explore/acs/ledger.jsonl` —— 节点树（**只读**）
- `{{CAMPAIGN}}/explore/acs/facts.jsonl` —— 事实层（**只读**）
- `{{VM3_ROOT}}/instances/<VP>/result.json` —— 每个实例的 verdict / evidence / exploration
- `{{VM3_ROOT}}/instances/<VP>/notes.md` —— 实例自述（坑与复现命令）
- `{{CAMPAIGN}}/explore/lstsq/<node_id>.md` —— 探索卡（**你只写第②段**）

## 二、你要做的四件事

### 1. 逐节点裁决
对每个节点给出：
- `decision`：`采信` / `存疑` / `驳回`
- `info_gain`：`high`（有新机制或新死路）/ `mid`（确认已知）/ `none`（无新信息）
- `reason`：≤80 字，必须指向至少一条可定位证据（`result.json` 路径、`fact_id`、`ledger:<行号>`）
- `next`：≤60 字，下一步具体动作（或"停止此分支"）

判定纪律：
- **`info_gain=none` 只能给「既无新事实、又无新死路、又无新方向」的节点**；单纯 `INCONCLUSIVE` 不等于 none（若它排除了一个方向，记 mid）。
- `FAIL` 可能是高价值（否证也是信息）；`PASS` 也可能是 none（确认已知）。
- 与 `facts.jsonl` 已有事实重复的，记 `none` 并写 `dup_of: <fact_id>`。

### 2. 写卡的裁决段
对每个节点，替换 `{{CAMPAIGN}}/explore/lstsq/<node_id>.md` 中：

```
## ② 裁决摘要段（指挥官 A 写，≤100 字）
```

之后**第一个 ``` 代码块**的内容，格式固定：

```
[S1.5 裁决] 采信|存疑|驳回 —— <一句话理由>；下一步：<并入方向X / 停止此分支 / 移交 L2>。
```

**只改这一段。禁止改动第①段、标题、其它任何内容。** 改前必须已有备份（启动器已自动 cp 到 `explore/acs/cards-backup-{{WAVE}}/`）。

### 3. 输出 `{{CAMPAIGN}}/explore/acs/master-{{WAVE}}.json`

严格按此 schema（UTF-8，缩进 1）：

```json
{
 "wave": "{{WAVE}}",
 "by": "master-{{WAVE}}",
 "ts": "<ISO8601>",
 "nodes": [
  {"node_id": "...", "decision": "采信|存疑|驳回", "info_gain": "high|mid|none",
   "reason": "...", "next": "...", "evidence_refs": ["result.json 路径或 fact_id"]}
 ],
 "health": {"inconclusive": ["VP-..."], "mismatch": [{"vp":"...","vp_state":"...","result":"..."}], "not_started": []},
 "eig": [
  {"hypothesis": "...", "affects_cases": ["c0","c6"], "gap": "无真机证据", "eig": 9.0}
 ],
 "next_wave": [
  {"vp": "VP-4xx", "title": "...", "node_id": "...", "parent": "...", "quota": 1, "why": "..."}
 ]
}
```

### 4. 下一波建议（只写草案，不启动）
- `eig` 按「影响 case 数 × 证据缺口」降序，最多 5 条。
- `next_wave` 最多 3 个 VP，每个必须挂到已有 `node_id` 上，并标 `quota`（预计真机发数）。
- **不得修改 registry、不得启动任何进程、不得提交平台。**

## 三、硬约束（违反即作废）

1. **可写**：`explore/lstsq/*.md` 的第②段、`explore/acs/master-{{WAVE}}.json`。
2. **禁止写**：`ledger.jsonl`、`facts.jsonl`、`result.json`、`registry/verification-points.yaml`、`instances/**`。
3. **禁止**：调用任何平台提交脚本/接口；启动 wave；删除文件。
4. **必须**：每条裁决带 `evidence_refs`；无证据的裁决写 `存疑` 而不是猜。
5. 完成后在终端打印一行：`MASTER_DONE {{WAVE}} nodes=<n> none=<n> next=<n>`。

## 四、预算与终止

- 预算：≤25 分钟、≤120 步。
- 若 `absorb-{{WAVE}}.json` 显示某节点 `missing`（无 result.json），该节点直接记 `存疑` + `reason="NO_RESULT"`，不要重跑。
- 若输入文件缺失或损坏，落 `master-{{WAVE}}.json` 并在 `health` 里记 `input_error`，然后结束（不要猜）。
