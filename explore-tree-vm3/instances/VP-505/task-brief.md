# verimode3 实例任务书 · VP-505

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W19:VP-306` 列均衡+C 探针可组合且数值等价；C 仅变 2~16 ulp、C 端误差改善 ~1.44x，列均衡有效但收益在解端，毒值与列尺度弱相关。〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`shared:tikicpulib-no-perf-or-numerics-gate` 本地CPU仿真（tikicpulib）无周期计数且对真机错误变体均数值PASS（c0与c6同shape仅差数据），本地仅能验编译，真机每假设需耗1发额度。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/docs/架构契约-官方原型.md〕；`lstsq:gate-window-probe-6shot` 门禁测绘 6 发定论：ubSol[nk−1]/solution[n*k-1] 取 0/±1/+10/+100/2×原值/4×原值 全部安全（8 case=tot〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕
- **已排除（24h 内不要再试）**：`lstsq:c6-ubsol-nan-inf-refuted` 已排除：c6 的 ubSol[nk-1] 为 NaN/Inf/denormal/超大值；V214 指数→time 桶实测其落在 exp 128-135（量级 2〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/state/explore-facts-20261019.jsonl〕；`eigh:device-x86-f32-divergence-hypothesis` 已排除：真机与x86存在f32基础算子差异的推论；真机侧信道探针实测two-float基础算子bad=4，与x86完全一致。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md〕；`eigh:a2-gm-slice-oob-hypothesis` 已排除：A2 GM分片越界假说；真机探针实测GetTaskRation()=1且GetBlockNum()∈[16,47]（<48）。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md〕
- **未测**：`wave:W19:n-lastslot-c-error` 裁决=存疑（info_gain=none）：NO_RESULT：仅本地元素级定位计划；五条数值路径已由 n03/n04/n05/V216 排除。；下一步：先跑零〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W19.json〕
- 库规模：184 卡 / 92 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-505
- **波次**：W23（lstsq W23 主控循环 · nk-1 攻坚（golden 轨迹/误差分解/LAPACK 顺序/c2 残余/探针设计/safetybelt 移植；6 并发））
- **标题**：g05-probe-design · pr 分子计数器真机探针设计（零额度设计，1 发）
- **待验证假设**：pr 的分子=匹配元素数，可作为逐元素计数器；把 nk-1 设为 k×我们的原值（k=0.5/2），观察分子变化即可反推 golden[nk-1]/our 的比值区间。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-505/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 基于 V228（列均衡 + 只置 nk-1=0）生成 2 个探针变体：P1 = nk-1 用 0.5×原值；P2 = 2×原值（其余不动）。
J2 写出每种结果的三分支判读表（分子 = total-2 / total-1 / total）。
J3 本地仿真确认两变体编译通过、数值只影响 nk-1 一个元素。
J4 产出可直接提交的目录与命令（不执行提交）。
J1-J4 → PASS。node_id=g05-probe-design。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
底：work/W20-V228-colscale-lastslot/code（若不存在，用 work/W20-V220-lastslot-only/code 加列均衡）。
写 work/W23-V505-probe-{half,double}/ 与 notes/W23-VP505-probe-plan.md。
证据：diff.patch / sim.log / verdict_table.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-505/` 与 `/tmp/vm3-VP-505-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-505/campaign.db --campaign VP-505`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-505/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-505/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-505/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-505-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。

## 七、并发预算（本波）

本波共 6 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
