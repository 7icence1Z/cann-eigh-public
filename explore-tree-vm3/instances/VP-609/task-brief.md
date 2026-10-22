# verimode3 实例任务书 · VP-609

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`shared:gathermask-and-v-mte3-sync` 向量化与同步经验：GatherMask 压缩列需列压缩/广播模式，Jacobi 批量旋转可借鉴；一旦向量化必须加显式 V→MTE3 完成边（V240 已加，全标〔Desktop/CANNJudge-总库/02-资料/外部账号-复用经验-20261019.md〕；`wave:W27:VP-652` 分 case 门控（64<=mA<256 向量化，mA>=256 标量）：time 555,140→403,970µs（-27.3%，c1/c7 -59.8%、〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W27:lstsq:w27-l2-casegate` 裁决=采信（info_gain=high）：分 case 门控 time -27.3%、pr 0.991901→0.991727（仅 c11 多 5 元素），不〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W27.json〕
- **已排除（24h 内不要再试）**：`wave:W24:VP-603` V240 Axpy 向量化（+ubV[0,j) 清零）移植到 V228：编译 rc=0，solution+residuals dump 与 V228 逐位相同（〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`eigh:scalar-getvalue-setvalue-hotloop` 已排除：在热循环中继续使用标量GetValue/SetValue处理O(sweeps·n³)行/列更新而不向量化的方案。〔Desktop/CANNJudge-总库/03-性能设计/性能设计方法集.md〕；`lstsq:refuted-18-subs-and-20-probes` 已排除：平台按 batch 调 kernel、读写路径、核数、UB 容量/累积、清零、屏障、DataCopy、dtype/bf16 等（18 发与基线逐位相同）〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-交接-20261018-晚.md〕
- **未测**：`wave:W24:VP-608` eigh n>128：N200OPT tridiag DMA 59,697+bkt 398=60,147/batch(n=200)；真机 412->453s 表〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- 库规模：309 卡 / 106 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-609
- **波次**：W33（W33 崩因判别与精度收口（gemini-4-argon 复核后的 10 个正交变体 → 10 并发 + 串行提交））
- **标题**：对照 · 全标量 + 全双字（无向量路径基准）
- **待验证假设**：若全标量路径能 12/12，则向量化分支应整体废弃
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-609/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
本地两 shape PASS；源码中不存在任何 AscendC::Mul/ReduceSum 调用；wall_ms 预期 +100%~200%

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
基线 W32-V712；关闭 64..256 门控且删除向量实现，全部走标量 tsum_mul。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-609/` 与 `/tmp/vm3-VP-609-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 45 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-609/campaign.db --campaign VP-609`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-609/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-609/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-609/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-609-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 2 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
