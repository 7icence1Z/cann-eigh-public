# verimode3 实例任务书 · VP-612

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W24:VP-606` eigh n=50,b=3 的 2% 反号与 deflation 阈值无关：审计 submit/code kernel 仅 dsteqr EPS_F=2^-53〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`eigh:judge-spec-and-todo` eigh 判分口径 n ∈ [1, 512]、batch ∈ [1, 64]，保证 A_eff 特征值互异（最小间隔 ≥ 1e-4·‖A_eff‖₂），无重根问〔Desktop/CANNJudge-总库/02-资料/交接与快报/cannjudge-eigh-交接-20261010.md〕；`eigh:eval-metric-and-sim-baseline` eigh 平台判分口径为 rtol=atol=5e-3（THRESH=1e-4）下逐列符号匹配率 precision_ratio，12 个测试点全 Pass 为〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/discussion/brief-n24-port.md〕
- **已排除（24h 内不要再试）**：`wave:W25:VP-612` n=50 b=3 uplo=0 本地 117 次 sim（12 族×3seed+22 配置+36 次 log 谱 seed）：真整列反号最多 1/150=0.6〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:lstsq:w25-e7-n50-repro` 裁决=驳回（info_gain=high）：117 次扫描真整列反号 ≤0.67% 且全伴 NaN；无 NaN 族恒 0 ⇒ 平台 tc4 不可本地复现；下一步〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W25.json〕；`wave:W24:VP-607` n=64 pairs(gap=1e-7) 12 seeds：er=7.53%(对应tc1/tc7的6.6%)，反号仅4/768=0.52%，失配元素100%落在〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **未测**：（无命中）
- 库规模：224 卡 / 100 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-612
- **波次**：W25（W25 真机清单第二波（eigh 4 个零分 case 攻坚 + 墙值标定 + lstsq 性能收尾 → 10 并发））
- **标题**：E7 · eigh n=50 反号的独立复现（不实现修复，先造出 ≥1% 反号）
- **待验证假设**：平台 tc4/tc10 的 2% 反号可以在本地用「f32 输入 + 大动态范围/近简并」输入复现；若能复现，说明失配来源是输入侧而非 f64 判分口径。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-612/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 枚举 SIM_A_DIST 支持的分布 + 自定义 diag/offdiag 生成器，建立 8~12 组输入族（跨 1e-6..1e6、近简并 gap 1e-7、重复特征值、整列同号）。
J2 每组 n=50 b=3 × 3 seed 跑本地 sim，记录反号位数/总位数、lambda_relmax、pr_V。
J3 判定：至少 1 组反号率 ≥1% → PASS（复现成立，给出最小可复现参数）；全 0 → FAIL（写死因：本地不可复现，平台差异在输入或判分口径）。
J4 若 PASS，给出「该输入族的谱特征」并交 VP-611 做因果验证（只写结论，不改代码）。
node_id=w25-e7-n50-repro。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
基线 kernel：/home/wzh/go/cannjudge/eigh/submit/code（当前线上版，md5 936c99bc…）
仿真：bash /home/wzh/go/cannjudge/eigh/work/dstedc/sim/run.sh 50 3 U <seed>
自定义输入：先读 work/dstedc/sim/sim_main.cpp 的 SIM_A_DIST/SIM_PAIR_GAP 解析，再决定是否需要在 /tmp 副本上扩展（不得改仓库内共享 sim_main.cpp；改则复制到 /tmp/vm3-VP-612-sim/ 编译）。
写 /home/wzh/go/cannjudge/eigh/work/W25-V612-repro/ + docs/W25-VP612-repro.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-612/` 与 `/tmp/vm3-VP-612-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 55 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-612/campaign.db --campaign VP-612`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-612/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-612/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-612/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-612-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
