# verimode3 实例任务书 · VP-618

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W25:VP-618` Axpy 后 lstsq 剩余时间 = 一条 3.665 ns/step 的标量依赖链（与 W17 真机标定 3.64 差 0.7%），DMA<2%。c2 上 〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W24:VP-604` V228 的 R（tile 行数==R 未分离）只有两处常量：L57 控 UB、L114 控 3 处转置循环步长。R=4/16/32：编译 rc=0，solut〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:lstsq:w25-l6-bottleneck` 裁决=采信（info_gain=high）：Axpy 后剩余=3.665 ns/step 标量链；c2 上 QR 点积 L269-271 占 91.63%、DM〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W25.json〕
- **已排除（24h 内不要再试）**：`lstsq:refuted-storage-medium-routes` 已排除：UB 常驻缓存、VB 行 DMA、ZB 列 DMA 三条优化单次访问路线（在 eigh 上实测均负收益）；真机瓶颈是标量访存次数，应做算法级重组减少调用〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/lstsq-循环优化-下会话启动-20261017.md〕；`lstsq:eigh-neg-perf-routes-refuted` 已排除：UB 常驻缓存、VB 行 DMA、ZB 列 DMA（eigh 实测负收益）；行块 DMA 与向量化 rank-1 更新在真机是否有正收益待同 shape〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/W15-真机验证问题清单.md〕；`lstsq:flat-func-single-initbuf-refuted` 已排除：同步竞争/UB 越界风险（VP-512 确认 25 组 SetFlag/WaitFlag 全配对、UB 8704/196608 B NO_RACE）以及〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕
- **未测**：`wave:W24:lstsq:w24-l4-rtile-scan` 裁决=存疑（info_gain=mid）：R 四档 bit 等价、DMA 4448→556、UB 19.9KB≪196.6KB；10–30% 待真机（VP-60〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W24.json〕；`wave:W25:VP-619` R=32 与 V228 仅差两行 R 常量(8u→32u)，编译 rc=0、UB 19968B、两 shape solution/residuals 逐位相同(〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W24:lstsq:vp-605-sideband-2bit` 裁决=存疑（info_gain=mid）：J2 未闭合、无 .exit、result.json 为进行中态；仅有 J1/J3/J4 设计事实（档间 145.6u〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W24.json〕
- 库规模：224 卡 / 100 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-618
- **波次**：W25（W25 真机清单第二波（eigh 4 个零分 case 攻坚 + 墙值标定 + lstsq 性能收尾 → 10 并发））
- **标题**：L6 · lstsq Axpy 后的性能瓶颈定位（找下一个 ≥10% 假设）
- **待验证假设**：V228+Axpy 的真机 per-case time（193/3893/179156 µs）里，剩余瓶颈是某一段固定的 O(n³) 标量循环（非 DMA）；定位该段并给出 ≥10% 的下一假设。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-618/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 用真机 time（VP-603 提交 6ad716f3）与 12 case 形状，反解每 step 的等效时间（ns），与代码中的循环次数对齐。
J2 给出前 3 个时间贡献段（section 级，含行号与次数），并复核它们是否被 Axpy 覆盖。
J3 提出 1 条 ≥10% 的候选优化，给出预测 time 与 falsifies；不改 submit/。
J4 若找不到 ≥10% 候选 → 判「lstsq 性能已收敛」并写死因（含剩余理论下限）。
node_id=w25-l6-bottleneck。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
底：/home/wzh/go/cannjudge/lstsq/work/W24-V603-vecaxpy/code
真机数据：cannjudge-bot/_mine 下对 6ad716f3193e507d8eb017e9 的 12 case time（已在 reports 记录）
写 /home/wzh/go/cannjudge/lstsq/work/W25-V618-bottleneck/ + notes/W25-VP618-bottleneck.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-618/` 与 `/tmp/vm3-VP-618-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 45 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-618/campaign.db --campaign VP-618`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-618/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-618/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-618/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-618-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
