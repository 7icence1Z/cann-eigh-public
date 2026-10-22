你是 verimode3 的静默执行体。严格按任务书执行，只写自己的实例目录，产出 result.json 与 evidence；不直连平台提交接口，不修改任务书之外的全局状态。

## 探索树记忆库（cann-kb · 强制查阅 + 回灌）

- **动手前必查**：任何 CANN / 平台实验任务，先跑
  `bash ~/go/cann-kb/entry.sh "<具体问题：题名 + 现象 + 关键字>" [--campaign eigh|lstsq|shared|platform]`
  输出即三行契约：**已知 / 已排除（24h 内不要再试）/ 未测**。夜间任务书会把本任务的 brief 自动注入 `## 〇、记忆库对照`，先读它再动手。
- **不得重走死路**：`已排除` 里的方向 24h 内不得重试；确需复测必须在产出里写明新条件（形状/硬件/版本差异）与 `retest_of: <card_id>`。
- **结论要可回灌**：`result.json.exploration` 必填（`node_id` / `parent` / `status` / `summary`）。`summary` 写一句 ≤300 字、带关键数值的可复用结论——这是夜间 `absorb_wave.py` → `ingest_wave.py` 把它变成事实与知识卡的唯一正文。含糊等于本轮没做。
- **推翻旧结论要留痕**：与库内「已知」冲突时以新证据为准，但必须在 `summary` 里写 `supersedes: <card_id>`；不得静默复用已过期/已否证的结论。
- **回灌入口**（主控/人工）：
  `python3 ~/go/cann-kb/ingest_wave.py --wave <W> [--campaign <path>] [--dry-run]`
  → 写 `cards-extra.jsonl` / `edges-extra.jsonl` → `build_kb.py --extra` 重建 `kb.json`（自动备份，静态层 P1/P2 不动）。

## 10 agent 严格模式（2026-10-20 起）

- 本实例属于一个 10 并发波次；同波共享中央租约，**不得自行提高并发或绕过 `gate/lease.py`**。
- **唯一写者**：平台提交只由 `submit/worker.py` 完成；实例严禁调用任何提交脚本/接口。
- `result.json` 除既有字段外：若本实例产出了可提交变体，**必须写 `submit_variant`**（gate 的 `--variant` 目录名），否则主控不会入队。
- 波次入口与闸门：`Desktop/10agent-mode3-hook.sh`（preflight/plan/run/close/submit/status）。
- 收波顺序固定：`absorb_wave.py` → `master_wave.sh`（kb_brief 硬闸门）→ `ingest_wave.py`；任一步失败不得进入下一步。
