# verimode3 实例任务书 · VP-617

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`eigh:n200-gm-and-tile-opt-12-fail` 放开n≤200走GM dstedc的变体（safe200、N200GM、N200OPT分块DMA+UB常驻）在真机均导致12/12 Fail（整批331s~45〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md〕；`platform:vp02-criteria-and-toolchain-fixes` 修复verimode3工具链：VP-02移除不可测账号归属判据，改为J1(覆盖100%)/J2(3组×2并发429=0)/J3(回滚)；修复lease.py的_〔Desktop/CANNJudge-总库/00-规范与钩子/verimode3-工具链/README.md〕；`eigh:safe128-vbrow-and-colcache-no-gain` 真机验证safe128-bkt-vbrow（DataCopyPad安全）与m1dbkt-colcache均无加速（6/12 Pass，约241s），后续需在无g〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md〕
- **已排除（24h 内不要再试）**：`misc:repo-reorg-20261019-refuted` 已排除：2026-10-19总库整理（新增05-真机与W15 62文件、lstsq工程849文件、更新eigh工程733文件及39版versions）。〔Desktop/CANNJudge-总库/CHANGELOG.md〕；`wave:W25:VP-615` K 步编码已移植 eigh safe128 n≤128 路径（按 n 分 3 档）：n=16 下 K=0/1k/8k 的 w/V FNV 指纹逐位相同，改 K 〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`lstsq:flat-func-single-initbuf-refuted` 已排除：同步竞争/UB 越界风险（VP-512 确认 25 组 SetFlag/WaitFlag 全配对、UB 8704/196608 B NO_RACE）以及〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕
- **未测**：`wave:W25:VP-617` eigh 12/12 Fail：UB 越界不成立（N200OPT 59,328 B、safe200 7,424 B < 188,416 B）。N200OPT n〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- 库规模：224 卡 / 100 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-617
- **波次**：W25（W25 真机清单第二波（eigh 4 个零分 case 攻坚 + 墙值标定 + lstsq 性能收尾 → 10 并发））
- **标题**：E12 · eigh n>128 的 12/12 Fail 根因审计（FileNotFoundError 来源）
- **待验证假设**：safe200/N200GM/N200OPT 的 12/12 Fail 由「有一个 case 未产出 profiler/输出文件」触发整批覆盖，根因是内核在大 n 路径上崩溃（UB 越界/非法访问），不是平台时间墙。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-617/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 收集历史 3 次 Fail 的原始响应（sid 6ad30845 / 6ad6bdb6 / 6ad6c739）与 msg 原文，逐字比对。
J2 静态审计 safe200 与 N200OPT 的大 n 路径：UB 分配总量、InitBuffer 参数、GM 越界风险点，产出「崩溃候选点」表（每点给行号 + 触发条件）。
J3 用本地 CPU sim 在 n=200 上跑（若内存允许）或 n=192 降级，确认是否有越界/NaN（给日志）。
J4 结论：给出「整批覆盖」机制的准确表述 + 3 条排查建议；不得猜测平台实现。
J5 写死因/结论卡，供 VP-613/614 复用。
node_id=w25-e12-fnf-root。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
证据：~/go/cannjudge/eigh/CHANGELOG.md（2026-10-17 Round 3）与 /mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md
代码：variants/safe200/、Desktop 总库 versions/vN200opt-20261020
写 /home/wzh/go/cannjudge/eigh/work/W25-V617-fnf/ + docs/W25-VP617-fnf.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-617/` 与 `/tmp/vm3-VP-617-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 45 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-617/campaign.db --campaign VP-617`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-617/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-617/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-617/notes.md`（3~10 行：怎么测的、坑、复现命令）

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
  "submit_variant": "<可提交时必填：gate --variant 的目录名，如 W25-V620-baseline；不提交则留空>",
  "exploration": {
    "node_id": "<campaign>:<topic>，如 lstsq:vp-501-n200-opt（必填，L0 吸收用）",
    "parent": "<已有 node_id 或 root>",
    "status": "done | dead_end | uncertain",
    "summary": "≤300 字可复用结论（含关键数值/否定词）；L0 原样吸收为事实，也是次日 KB 卡",
    "card": "explore/lstsq/<node_id>.md（可选）"
  }
}
```

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-617-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
