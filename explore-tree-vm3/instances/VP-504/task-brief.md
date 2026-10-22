# verimode3 实例任务书 · VP-504

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W19:n06-colscale-probe` 裁决=采信（info_gain=mid）：列均衡后 C 仅 ±2~16 ulp、C 端 ~1.44x 改善；毒值与列尺度弱相关。；下一步：并入列均衡主线，c11〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W19.json〕；`wave:W19:VP-306` 列均衡+C 探针可组合且数值等价；C 仅变 2~16 ulp、C 端误差改善 ~1.44x，列均衡有效但收益在解端，毒值与列尺度弱相关。〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`lstsq:no-viable-pass-route` lstsq 当前无可行 Pass 路线：精度（全链/单点 two-float、朴素 sgels、f32 SVD 全族）、结构（扁平函数+单次 InitBuffe〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕
- **已排除（24h 内不要再试）**：`eigh:r14-c1-c2-c3-c5-refuted` 已排除：C1(dstedc末列j=n-1污染)、C2(n>128保护return致tc2/5/8/11的pr=0，t≈102ms)、C3(dsteqr判据口径不〔Desktop/CANNJudge-总库/02-资料/交接与快报/第14-16轮-dsh协作-20261014/报告-方向3-高层轨迹.md〕；`lstsq:lastslot-nan-and-div-rounding-refuted` 已排除：lstsq末槽NaN/Inf/denormal/超大值及除法舍入原因；V215将solution末行置0使8个pr=0的case跃升至0.977–0.9〔Desktop/CANNJudge-总库/CHANGELOG.md〕；`lstsq:eigh-neg-perf-routes-refuted` 已排除：UB 常驻缓存、VB 行 DMA、ZB 列 DMA（eigh 实测负收益）；行块 DMA 与向量化 rank-1 更新在真机是否有正收益待同 shape〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/W15-真机验证问题清单.md〕
- **未测**：`wave:W19:n-lastslot-c-error` 裁决=存疑（info_gain=none）：NO_RESULT：仅本地元素级定位计划；五条数值路径已由 n03/n04/n05/V216 排除。；下一步：先跑零〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W19.json〕
- 库规模：184 卡 / 92 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-504
- **波次**：W23（lstsq W23 主控循环 · nk-1 攻坚（golden 轨迹/误差分解/LAPACK 顺序/c2 残余/探针设计/safetybelt 移植；6 并发））
- **标题**：g04-c2-residual · c2 的 29 个残余元素定位 + 修正草案（零额度）
- **待验证假设**：列均衡后 c2 仍差 29/3072，这些元素按行/列有结构（末 10 行或某一列），可用一次残差校正或换回代顺序消除。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-504/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 在本地复现 c2 规模（n*k=3072，取 n=512,k=6 与 n=384,k=8 两种候选），列均衡 + 置 nk-1=0。
J2 统计超容差元素的下标分布（行/列/是否连续），与 W21 的「末 10 行聚集」对照。
J3 测试 2 个候选修正：a) 回代后一次残差校正（x += R^{-1}(C-Rx) 的单步）；b) 回代从列主序改行主序。
J4 给出推荐修正与预期收益（能补多少元素），不直接改 submit/。
J1-J4 → PASS。node_id=g04-c2-residual。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
只写 /tmp/w23/vp504 与 notes/W23-VP504-c2-residual.md；仿真 shape 上限 m<=256,n<=128,batch<=2（内存墙）。
证据：sim.py / residual_map.json / report.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-504/` 与 `/tmp/vm3-VP-504-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-504/campaign.db --campaign VP-504`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-504/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-504/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-504/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-504-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。

## 七、并发预算（本波）

本波共 6 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
