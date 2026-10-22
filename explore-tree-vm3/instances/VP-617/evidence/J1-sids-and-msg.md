# J1 — 三次 Fail 的 sid 定位、结果核对与 msg 原文可得性（VP-617 / W25-E12）

## 1. sid 定位结果（任务书给的 3 个短前缀 → 完整 24 位）

| 任务书 sid | 完整 sid | 变体 | 真机结果 | 整批耗时 | 证据来源（行号） |
|---|---|---|---|---|---|
| `6ad30845` | `6ad30845193e507d8e4b9d80` | safe128（n>128 return） | **6/12 Pass**（非 Fail） | 181 s | `~/go/cannjudge/eigh/CHANGELOG.md:879` |
| `6ad6bdb6` | `6ad6bdb6193e507d8e832c5a` | N200GM2（n≤200 GM + blockDim 收缩） | **12/12 Fail**（缺 prof） | 412 s | Desktop `01-核心资产/eigh工程/CHANGELOG.md:975` |
| `6ad6c739` | `6ad6c739193e507d8e87c6a1` | N200OPT（分块 DMA + UB 常驻） | **12/12 Fail**（缺 prof） | 453 s | Desktop `CHANGELOG.md:1024-1028` |

**任务书前提错误（机器可判）**：`6ad30845193e507d8e4b9d80` 在本地 CHANGELOG 明确记为 **6/12 Pass，整批 181 s**
（`grep -n '6ad30845' ~/go/cannjudge/eigh/CHANGELOG.md` → `CHANGELOG.md:879`）。它不是 12/12 Fail，不能作为
「Fail 原始响应」样本。真正可比的 12/12 Fail 有 **4 次**：
`6ad19efdaad397b6d9ebe2e6`（largen-256，~190 s）、`6ad30a35193e507d8e4e7fd2`（safe200，331 s）、
`6ad6bdb6193e507d8e832c5a`（N200GM2，412 s）、`6ad6c739193e507d8e87c6a1`（N200OPT，453 s）。
另有一次 `6ad6ba0f193e507d8e815615`（N200GM 首发，165 s，评测在缺 prof 后提前终止）。

## 2. msg 原文可得性（关键限制）

- **平台任务响应里没有 msg/log 字段**（一手记录）：
  `Desktop/.../eigh工程/CHANGELOG.md:281` —
  「平台返回字段**仅** `{testcase_id, time, precision_ratio, testcase_status, score, type, best_time}` —— **无 log/stdout/msg**」。
- 于是历史 Fail 的「msg 原文」只有一处可引用串，来自**客户端 pipeline 异常**（不是平台 JSON 字段）：
  ```
  pipeline_submission.py:268
  FileNotFoundError: '<path>/0'
  ```
  引用处：`~/go/cannjudge/eigh/CHANGELOG.md:853`（largen-256）、`work/m4-compute-apply-20261016/CANNLab-接入操作手册-20261016.md:220`、
  Desktop `CHANGELOG.md:853`。
- **本地无原始响应存档**（证据见 §3）：既没有某次提交的响应 JSON/HTML dump，也没有 per-case `testcase_status`
  快照。因此「三份原始响应逐字比对」在本机**不可执行**；能做的只有对 CHANGELOG 的**二手转述**做一致性核对。

## 3. 搜索命令与输出（可复现）

```
$ cd ~/go/cannjudge/eigh && grep -rn '6ad6bdb6\|6ad6c739\|6ad30845\|6ad30a35\|6ad19efd' --include='*.md' --include='*.json' . 
CHANGELOG.md:853  （6ad19efd… 真机 190s 触发 ~180s 墙，FileNotFoundError: '<path>/0'）
CHANGELOG.md:879  （6ad30845… → 6/12 Pass 恢复，181s）
CHANGELOG.md:909  （6ad30a35… → 12/12 Fail，331s，msg 与 largen-256/vbrow 逐字相同）
work/m4-compute-apply-20261016/REAL-MACHINE-PLAN-20261017.md:36
work/m4-compute-apply-20261016/CANNLab-接入操作手册-20261016.md:176,220,385
# 6ad6bdb6 / 6ad6c739 在 eigh/ 全域 0 命中（只有无关的 cceprint stub 地址 0x78ebc6ad6b59）

$ cd ~/go/cannjudge/eigh && git rev-parse --is-inside-work-tree
fatal: not a git repository        # eigh 无 .git，无法用 git log 追提交号

$ python3 - <<'PY'   # 全库文件级检索（cannjudge + verimode3）
...grep 6ad6bdb6|6ad6c739...
命中：verimode3/instances/VP-608/evidence/j1-audit.md:16-17（完整 sid 与结果表）
      verimode3/instances/VP-608/result.json:7
（即：唯一存档是上一轮实例的**审计笔记**，不是原始响应）

$ grep -c eigh ~/…/05-真机与W15-20261019/平台结果/trial-ledger.jsonl
0        # verimode3 的 trial-ledger 只记 lstsq，eigh 提交不在其中

$ grep -rln 'testcase_status' ~/go/cannjudge/eigh --include='*.json' --include='*.jsonl'
（0 命中 json/jsonl；仅命中 README.md / 任务书.md / CHANGELOG.md / docs 的**说明文字**）

$ grep -rln 'FileNotFoundError' ~/go/cannjudge/eigh --include='*.md' --include='*.json' --include='*.jsonl' --include='*.log'
./work/m4-compute-apply-20261016/CANNLab-接入操作手册-20261016.md
./CHANGELOG.md
```

## 4. 「逐字比对」能做到的部分（二手一致性核对）

| 提交 | 错误描述措辞（CHANGELOG 原文） | 是否同一串 |
|---|---|---|
| `6ad19efd…` largen-256 | `FileNotFoundError: '<path>/0'`（Running ~190 s 后触发 ~180 s 墙） | 基准串 |
| `6ad30a35…` safe200 | 「msg 与 largen-256/vbrow **逐字相同**」（L909） | 一致（转述） |
| `6ad6bdb6…` N200GM2 | 「**同一 prof 缺失**」（Desktop L975） | 一致（转述，未给串） |
| `6ad6c739…` N200OPT | 「**12/12 Fail**（缺 prof）」（Desktop L1028） | 一致（转述，未给串） |

结论：4 次 Fail 在 CHANGELOG 中都被归为**同一条 profiler 缺失错误**，但**没有一份原始响应文本可供逐字节 diff**。

## 5. J1 判定

- **已满足**：三个 sid 全部定位到 24 位完整号、变体、结果与整批耗时；并纠正了任务书把 safe128 当 Fail 的前提错误。
- **未满足**：三份**原始响应**与 msg 原文的逐字比对 —— 本地无存档，平台响应本身也无 msg 字段。
- ⇒ **J1 = INCONCLUSIVE（缺原始响应归档）**。缺失项精确表述：
  「缺 `6ad30845193e507d8e4b9d80` / `6ad6bdb6193e507d8e832c5a` / `6ad6c739193e507d8e87c6a1` 三次提交的平台响应原文
  （含顶层 error/msg 与 per-case `testcase_status`）本地快照；现有只有 CHANGELOG 转述。」
