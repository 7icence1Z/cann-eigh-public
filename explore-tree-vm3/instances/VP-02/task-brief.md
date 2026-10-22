# verimode3 实例任务书 · VP-02

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-02
- **波次**：W1（并发与容量（能否撑起 40-60 真实在途））
- **标题**：模型数 ≠ 并发容量（同源分组）
- **待验证假设**：37 (:7789) + 13 (:8080) 个模型分属多个独立上游账号
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-02/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
（2026-10-17 修订：原判据含"组数与独立 provider 账号数一致"，API 无法审计 ⇒ 不可判定，
 会永久锁死 INCONCLUSIVE。改为下列三条可机器判定的判据；账号归属只记入 notes，不参与判定。）

J1 映射覆盖 100% 模型 id：7789 的 37 个 + 8080 的 13 个都要出现在映射表里（机器计数）。
J2 抽样 3 个组，每组 2 并发：HTTP 429 == 0（超时/空正文不算 429，单独记录）。
J3 rollback_ok == true：实验后 group_caps 必须与实验前逐键一致。

三条全满足 → PASS；J3 失败 → FAIL（配置被改脏）；
J2 出现 429 → FAIL 且该组 cap 必须锁 1；只有 J1 失败 → FAIL。
账号归属/独立账号数：无审计通道，**不得**作为结论依据。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
一条命令（内部自动：备份 → 改 group_caps → 2 个独立进程并发 → 立即回滚 → 核验）：
  cd /home/wzh/go/verimode3 && python3 tools/vp/vp02_group_cap.py --out /tmp/vm3-VP-02/group-cap.json
  # 默认抽 3 个 cap<=1 的组（bridge-7789 / gw-8080-free / gemini-7790）
  # 结构化输出即证据：experiments[].requests[].code、e429、rollback_ok
模型目录（只读）：
  curl -sS --noproxy '*' http://127.0.0.1:7789/v1/models
  curl -sS --noproxy '*' http://127.0.0.1:8080/v1/models
判读：rollback_ok 必须 true（否则置 FAIL 并用 channels.yaml.bak-vp02-* 恢复）；
      某组 2 并发出现 429 → 该组 cap 必须锁 1，并写进结论。
纪律：组内 2 并发只能打同组通道（同源账号），跨组并发不算数。
账号归属无法从 API 审计 ⇒ 只写"同源组候选"，不得声称等于独立账号数。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-02/` 与 `/tmp/vm3-VP-02-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-02/campaign.db --campaign VP-02`
   （init → transition 合法迁移；终止用 check-termination）。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-02/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/VP-02/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-02/notes.md`（3~10 行：怎么测的、坑、复现命令）

## 六、result.json schema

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
  "notes": ""
}
```

## 七、并发预算（本波）

本波共 1 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
