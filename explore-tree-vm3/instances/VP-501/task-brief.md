# verimode3 实例任务书 · VP-501

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`shared:compile-time-shape-specialization` 编译期 shape 特化：Host 用 shape 选 S_CODE 使 kernel 得 constexpr，适用于 6 个 total 档（64/512/3〔Desktop/CANNJudge-外部账号-复用经验-20261019.md〕；`lstsq:no-viable-pass-route` lstsq 当前无可行 Pass 路线：精度（全链/单点 two-float、朴素 sgels、f32 SVD 全族）、结构（扁平函数+单次 InitBuffe〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕；`lstsq:judge-criteria-and-local-qr` lstsq 要求 12 个 testcase 的 solution 与 residuals 均满足 atol≤1e-4 且 rtol≤1e-4 全 Pass 才〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/goal-card.md〕
- **已排除（24h 内不要再试）**：`eigh:non-dstedc-chain-100pct-correct` 已排除：除dstedc本身外全链（dsteqr、自研tridiag及回溯）100%正确且0反号的绝对化结论。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/discussion/brief-dlaed2-sort.md〕；`eigh:mantissa-only-scan-flaw-and-no-printf` 已排除：仅扫尾数bits（45~24）不改f64 EPS而宣布「浮点假说被证伪」的结论（实验缺陷）；且平台无stdout，PRINTF侧信道不可用。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md〕；`eigh:ub-limit-and-scipy-driver-trap` 已排除：n=64 靠省掉 QL/AB 段实现全 UB 及 scipy evr/ev 驱动；纯 UB 上限为 n=56（n=57 需 189844B > 1884〔Desktop/CANNJudge-工作流钩子.md〕
- **未测**：（无命中）
- 库规模：184 卡 / 92 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-501
- **波次**：W23（lstsq W23 主控循环 · nk-1 攻坚（golden 轨迹/误差分解/LAPACK 顺序/c2 残余/探针设计/safetybelt 移植；6 并发））
- **标题**：g01-golden-family · golden 算法族判定（SVD vs f32-QR 顺序，零额度）
- **待验证假设**：平台 golden 在病态方向（nk-1）上与我们的 f32 QR 分歧；若 golden 来自 f64 SVD（numpy lstsq 默认 gelss）或 f32 LAPACK sgeqrf 朴素顺序，则本地可复现「除 nk-1 外全对」的签名。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-501/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 用 numpy float64 生成 cond≤1e3 的数据（多 seed：1/20261017/42/7），按平台 total 反推的 6 组 shape 各生成 3 组。
J2 计算三条候选 golden：G1=f64 SVD lstsq→f32；G2=f64 QR(gelsy)→f32；G3=numpy f32 顺序 QR（朴素 sdot/saxpy，非补偿）→f32。
J3 用我们的 kernel f32 顺序（含 tsum_add 补偿）作为「我们」，按 rel/abs 1e-4 统计每组的匹配数。
J4 找出哪个候选能复现：8 组 total-1、c2≈3042、c11≈2399 的签名；给出匹配数表与置信度。
J5 结论二选一并写可证伪预测：H-A（转 SVD/Jacobi）或 H-B（转朴素 LAPACK 顺序）。
J1-J5 → PASS。node_id=g01-golden-family。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
只写 /tmp/w23/vp501 与 notes/W23-VP501-golden-family.md，不改 work/ 与 submit/。
shape 反推：total∈{64,512,3072,45,300,2400}；约束 m<=1024,n<=512,k<=64,batch<=32。
证据：matrices.py / match_table.json / report.md

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-501/` 与 `/tmp/vm3-VP-501-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-501/campaign.db --campaign VP-501`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-501/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-501/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-501/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-501-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。

## 七、并发预算（本波）

本波共 6 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
