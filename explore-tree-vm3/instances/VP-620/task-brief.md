# verimode3 实例任务书 · VP-620

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W25:lstsq:w25-o1-baseline` 裁决=采信（info_gain=high）：submit/code 曾为 N200OPT 谱系（md5 936c99bc）；已按 safe128 恢复（md5 〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W25.json〕；`platform:submit-gate-and-polling-rules` 唯一提交入口为 submit_gate.sh 直调（worker 传 --source 必 rc=2），轮询必用 node cdp_poll.js；编译日志与 〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/lstsq-标准模式三循环优化-交接-20261017.md〕；`platform:vp02-criteria-and-toolchain-fixes` 修复verimode3工具链：VP-02移除不可测账号归属判据，改为J1(覆盖100%)/J2(3组×2并发429=0)/J3(回滚)；修复lease.py的_〔Desktop/CANNJudge-总库/00-规范与钩子/verimode3-工具链/README.md〕
- **已排除（24h 内不要再试）**：`wave:W25:VP-620` 01:53基态≠submit/code：其kernel md5 936c99bc(mtime 09:42)含[N200OPT]且无n>128守卫，属12/12 〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`misc:repo-reorg-20261019-refuted` 已排除：2026-10-19总库整理（新增05-真机与W15 62文件、lstsq工程849文件、更新eigh工程733文件及39版versions）。〔Desktop/CANNJudge-总库/CHANGELOG.md〕；`wave:W24:VP-603` V240 Axpy 向量化（+ubV[0,j) 清零）移植到 V228：编译 rc=0，solution+residuals dump 与 V228 逐位相同（〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **未测**：`wave:W25:VP-619` R=32 与 V228 仅差两行 R 常量(8u→32u)，编译 rc=0、UB 19968B、两 shape solution/residuals 逐位相同(〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- 库规模：224 卡 / 100 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-620
- **波次**：W25（W25 真机清单第二波（eigh 4 个零分 case 攻坚 + 墙值标定 + lstsq 性能收尾 → 10 并发））
- **标题**：O1 · eigh 回滚包：把线上最优安全版重建为 gate 可提交变体（W24 rowdma 慢 10.7%）
- **待验证假设**：当前 eigh latest（W24-V610-rowdma）比 01:53 的基态慢 10.7%（411s vs 371s 整批），pr 逐位相同；重建基态为可提交变体并校验 md5，即可一键回滚。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-620/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 从 eigh/submit/code 与 variants/safe128 比对，确认哪一份对应 01:53 提交（pr 0.6566）的代码；给出 4 文件 md5。
J2 重建 variants/W25-V620-baseline/（4 文件），与 submit/code 逐文件 md5 相同。
J3 语法编译 rc=0。
J4 产 submit-candidate（campaign=eigh，variant=W25-V620-baseline）+ 回滚判据（提交后应回到 pr 0.6566、整批 ≈371s）。
node_id=w25-o1-baseline。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
源：/home/wzh/go/cannjudge/eigh/submit/code（kernel md5 936c99bc07bfcf0d9e929e7e260d529c）
产出：/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V620-baseline/
纪律：只复制与校验，不得改任何源码

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-620/` 与 `/tmp/vm3-VP-620-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 20 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-620/campaign.db --campaign VP-620`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-620/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-620/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-620/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-620-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
