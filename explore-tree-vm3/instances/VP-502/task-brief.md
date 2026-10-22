# verimode3 实例任务书 · VP-502

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`lstsq:judge-criteria-and-local-qr` lstsq 要求 12 个 testcase 的 solution 与 residuals 均满足 atol≤1e-4 且 rtol≤1e-4 全 Pass 才〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/goal-card.md〕；`lstsq:gate-window-probe-6shot` 门禁测绘 6 发定论：ubSol[nk−1]/solution[n*k-1] 取 0/±1/+10/+100/2×原值/4×原值 全部安全（8 case=tot〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕；`wave:W19:VP-303` QR 投影累加的两浮点补偿既不降 C=QᵀB 的误差（±10% 随机涨落）也不降解误差（n64 1.005x / n128 1.277x 变差），C 端不是累加〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **已排除（24h 内不要再试）**：`eigh:tc4-tc10-n25-refuted` 已排除：平台提交6accad97中tc4/tc10的pr逐位不变，否证n=25假设，排除法确定为(50,3)。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/explore/acs/ledger.jsonl〕；`lstsq:refuted-micro-variants` 已排除：W17-V77-backsub、V216-lastslot-div（two-float 除法舍入）及 W15-V48-split（4 KB 分块）等变体〔Desktop/lstsq-W17-10agent并行-准备与结果-20261019.md〕；`lstsq:lastslot-nan-and-div-rounding-refuted` 已排除：lstsq末槽NaN/Inf/denormal/超大值及除法舍入原因；V215将solution末行置0使8个pr=0的case跃升至0.977–0.9〔Desktop/CANNJudge-总库/CHANGELOG.md〕
- **未测**：（无命中）
- 库规模：184 卡 / 92 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-502
- **波次**：W23（lstsq W23 主控循环 · nk-1 攻坚（golden 轨迹/误差分解/LAPACK 顺序/c2 残余/探针设计/safetybelt 移植；6 并发））
- **标题**：g02-lastslot-decomp · nk-1 误差分解（R 对角 / C / 除法，零额度）
- **待验证假设**：nk-1 的误差主要由最后 pivot R[n-1][n-1] 的 f32 表示误差放大，而非 C 或除法；若把 R 对角单独用 f64 算，nk-1 误差应下降 1~2 个数量级。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-502/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 用 float32 逐步复刻 kernel 的 Householder QR（含 tsum_add 的 TwoSum 补偿）+ 回代，在 6 组 shape × 3 seed 上跑。
J2 做 4 个对照：a) 基线；b) 仅 R 对角用 f64 计算再存 f32；c) 仅 C 用 f64；d) 仅回代除法用 f64。
J3 记录 nk-1 的相对误差与「与 f64 参照的匹配数」四个变体的差异。
J4 判定主贡献项（>50% 误差来源）并给出对应最小改动方向（不要直接实现 kernel）。
J1-J4 → PASS。node_id=g02-lastslot-decomp。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
只写 /tmp/w23/vp502 与 notes/W23-VP502-lastslot-decomp.md。
参考 kernel：/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp（md5 ef23678c…，只读）。
证据：sim_qr.py / decomp_table.json / report.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-502/` 与 `/tmp/vm3-VP-502-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-502/campaign.db --campaign VP-502`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-502/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-502/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-502/notes.md`（3~10 行：怎么测的、坑、复现命令）

## 六、result.json schema（`exploration` 是回灌契约，必填）

```json
{
  "vp": "VP-xx",
  "verdict": "PASS | FAIL | INCONCLUSIVE",
  "evidence": [
    "可复现的命令/数值/计数，每条一行"
  ],
  "artifacts": [
    "instances/VP-xx/xxx.json"
  ],
  "cost_tokens_est": 0,
  "notes": "",
  "exploration": {
    "node_id": "<campaign>:<topic>，如 lstsq:vp-501-n200-opt（必填，L0 吸收用）",
    "parent": "<已有 node_id 或 root>",
    "status": "done | dead_end | uncertain",
    "summary": "≤300 字可复用结论（含关键数值/否定词）；L0 原样吸收为事实，也是次日 KB 卡",
    "card": "explore/lstsq/<node_id>.md（可选）"
  }
}
```

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-502-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。

## 七、并发预算（本波）

本波共 1 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
