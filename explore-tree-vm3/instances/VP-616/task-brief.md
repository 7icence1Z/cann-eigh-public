# verimode3 实例任务书 · VP-616

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W24:VP-610` safe128（无 gm-ub-cache）基底重建行块 DMA 变体（VB 行整行 DataCopyPad + out 常驻 UB，54 行 diff）：编译〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`eigh:strided-scalar-gm-re` A/Q 放 workspace 并用 `__gm__ float*` 跨步（stride n）标量访问会导致极慢，超过 3s 触发 case1 直接 RE，GM〔Desktop/CANNJudge-总库/02-资料/交接与快报/cannjudge-eigh-交接-20261010b.md〕；`eigh:datacopypad-ub-bound-and-pr` GM标量访问改DataCopyPad批量搬运，修正Q直拷与跨迭代同步；UB上限196608B故n≤152/153全驻、超限保护return防RE(507035)〔Desktop/CANNJudge-总库/02-资料/交接与快报/cannjudge-进展快报-20261011.md〕
- **已排除（24h 内不要再试）**：`wave:W25:VP-616` TransposeGm(submit/code L2521)=4n² 次 GM 标量(n=200:160000)，改行块 DataCopyPad(CB=8：ZB〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:eigh:w25-e11-transpose-tile` 裁决=驳回（info_gain=mid）：4n² 改行块 DataCopyPad：编译/数值/对齐全 OK，但 9.4µs/次上界下只值 1.50s=2.0% 〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W25.json〕；`wave:W25:VP-614` eigh n=200 分块变体 W25-V614-n200tile 打包为 gate 候选：底 vN200opt(936c99bc)+R=80 行块搬，diff〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **未测**：`wave:W24:eigh:w24-e4-r-scan` 裁决=采信（info_gain=high）：无 const R（两处魔数 16）；DMA 收益上限 0.016%≪1% 阈值（VP-609/J4 预期表）；下一〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W24.json〕；`wave:W25:VP-619` R=32 与 V228 仅差两行 R 常量(8u→32u)，编译 rc=0、UB 19968B、两 shape solution/residuals 逐位相同(〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:VP-613` n=256 双守卫复核：ubFloats=271424B 属旧式虚报（Q 已在 GM 仍按 n² 计），W24 基实际 InitBuffer 核算 n=256/〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- 库规模：224 卡 / 100 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-616
- **波次**：W25（W25 真机清单第二波（eigh 4 个零分 case 攻坚 + 墙值标定 + lstsq 性能收尾 → 10 并发））
- **标题**：E11 · eigh TransposeGm 的 4n² 标量转置改行块 DataCopyPad
- **待验证假设**：n>128 时 TransposeGm 的 4n² 次 GM 标量访问是 backtransform 的主要搬运开销；改行块 DataCopyPad（32B 对齐、连续行）后 time 下降 ≥8%，数值 bit 级不变。
- **前置依赖**：VP-609

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-616/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 定位 TransposeGm 实现与调用点，统计 n=200/256 的标量访问次数与 4n² 关系。
J2 产出变体（≤80 行 diff），32B 对齐约束逐点核对（列出偏移与对齐）。
J3 语法编译 rc=0；本地 n=64/128 dump 与基底 bit 级一致（diff=0）。
J4 给预期 time 表 + falsifies（若 <8% 或若对齐不足则判负）。
J5 产 submit-candidate 或 INCONCLUSIVE（写明缺哪一步）。
node_id=w25-e11-transpose-tile。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
底：variants/safe128/（无 gm-ub-cache）
产出：variants/W25-V616-transtile/
数值对照：bash work/dstedc/sim/run.sh 64 1 U 5（与基底比对 dump）

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-616/` 与 `/tmp/vm3-VP-616-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 55 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-616/campaign.db --campaign VP-616`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-616/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-616/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-616/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-616-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
